#include "domain.h"

#include <EndpointSecurity/EndpointSecurity.h>
#include <bsm/libbsm.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <libproc.h>
#include <signal.h>
#include <spawn.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Key = std::array<uint32_t, 8>;

Key key(audit_token_t token) {
    Key result;
    std::copy(std::begin(token.val), std::end(token.val), result.begin());
    return result;
}

Key identity(audit_token_t token) {
    Key result{};
    result[5] = static_cast<uint32_t>(audit_token_to_pid(token));
    result[7] = static_cast<uint32_t>(audit_token_to_pidversion(token));
    return result;
}

int error_result(int code, const char *message, char *error, size_t size) {
    if (error && size) std::snprintf(error, size, "%s", code ? message : "");
    return code;
}

struct Process {
    audit_token_t token{};
    uint64_t observed_id = 0;
    uint64_t domain = 0;
    uint64_t command = 0;
    bool exited = false;
    bool kill_attempted = false;
    int wait_status = 0;
    std::vector<std::weak_ptr<Process>> children;
};

struct Command {
    pid_t pid = 0;
    uint64_t observation_floor = 0;
    bool pending = true;
    bool stopping = false;
    bool drained = false;
    std::shared_ptr<Process> root;
};

struct Domain {
    bool accepting = false;
    uint64_t gate_revision = 0;
    std::map<uint64_t, Command> commands;
};

struct Event {
    unsigned kind;
    uint64_t sequence;
    uint64_t global_sequence;
    audit_token_t actor;
    audit_token_t target;
    int wait_status = 0;
};

struct Observer {
    es_client_t *client = nullptr;
    std::timed_mutex api;
    std::mutex mutex;
    std::condition_variable changed;
    bool valid = true;
    char fault[256]{};
    uint64_t next_domain = 1;
    uint64_t next_command = 1;
    uint64_t next_process = 1;
    uint64_t global_sequence = 0;
    bool global_seen = false;
    std::array<uint64_t, 3> sequences{};
    std::array<bool, 3> sequence_seen{};
    size_t spawning = 0;
    std::map<uint64_t, Domain> domains;
    std::map<Key, std::shared_ptr<Process>> aliases;
    std::map<pid_t, std::shared_ptr<Process>> latest;
    std::vector<std::shared_ptr<Process>> processes;
#ifdef KODER_MACOS_DOMAIN_TESTING
    bool synthetic = false;
    pid_t planned_pid = 0;
    int planned_error = 0;
    audit_token_t planned_token{};
    int next_signal_error = 0;
    bool automatic_exit = false;
    bool pause_spawn = false;
    bool spawn_entered = false;
    bool pause_queue = false;
    bool queue_entered = false;
    std::deque<Event> queued;
    std::vector<std::pair<Key, int>> signals;
#endif

    void invalidate(const char *reason) {
        valid = false;
        std::snprintf(fault, sizeof(fault), "%s", reason);
        for (auto &[id, domain] : domains) {
            domain.accepting = false;
            for (auto &[command_id, command] : domain.commands) command.stopping = true;
        }
        for (auto &process : processes) kill(process);
        changed.notify_all();
    }

    int signal_token(audit_token_t token, int sig) {
#ifdef KODER_MACOS_DOMAIN_TESTING
        if (synthetic) {
            signals.emplace_back(key(token), sig);
            int result = next_signal_error;
            next_signal_error = 0;
            if (!result && sig == SIGKILL && automatic_exit)
                queued.push_back({3, UINT64_MAX, UINT64_MAX, token, {}, SIGKILL});
            return result;
        }
#endif
        // libproc returns the errno directly. ESRCH may mean an intervening
        // exec changed pidversion; it is never evidence of process exit.
        return proc_signal_with_audittoken(&token, sig);
    }

    void kill(const std::shared_ptr<Process> &process) {
        if (process->exited || process->kill_attempted || !process->domain) return;
        process->kill_attempted = true;
        int result = signal_token(process->token, SIGKILL);
        if (valid && result && result != ESRCH)
            std::snprintf(fault, sizeof(fault), "audit-token SIGKILL failed: %d", result);
    }

    bool stopping(const Process &process) {
        if (!process.domain) return false;
        auto domain = domains.find(process.domain);
        if (domain == domains.end()) {
            invalidate("event refers to a closed process domain");
            return true;
        }
        return domain->second.commands.at(process.command).stopping;
    }

    std::shared_ptr<Process> find(audit_token_t token) {
        auto found = aliases.find(identity(token));
        return found == aliases.end() ? nullptr : found->second;
    }

    std::shared_ptr<Process> ensure(audit_token_t token) {
        auto process = find(token);
        if (!process) {
            process = std::make_shared<Process>();
            process->token = token;
            process->observed_id = next_process++;
            processes.push_back(process);
            aliases.emplace(identity(token), process);
            latest[audit_token_to_pid(token)] = process;
        }
        return process;
    }

    void assign(const std::shared_ptr<Process> &process, uint64_t domain, uint64_t command) {
        if (process->domain && (process->domain != domain || process->command != command)) {
            invalidate("process ownership overlaps two commands");
            return;
        }
        process->domain = domain;
        process->command = command;
        domains.at(domain).commands.at(command).drained = false;
        for (auto &child : process->children)
            if (auto live = child.lock()) assign(live, domain, command);
        if (stopping(*process)) kill(process);
    }

    void receive(Event event) noexcept {
        std::lock_guard lock(mutex);
        try {
            if (event.kind < 1 || event.kind > 3) {
                invalidate("unexpected Endpoint Security event");
                return;
            }
            unsigned index = event.kind - 1;
#ifdef KODER_MACOS_DOMAIN_TESTING
            if (synthetic && event.sequence == UINT64_MAX)
                event.sequence = sequence_seen[index] ? sequences[index] + 1 : 0;
            if (synthetic && event.global_sequence == UINT64_MAX)
                event.global_sequence = global_seen ? global_sequence + 1 : 0;
#endif
            if ((global_seen ? event.global_sequence != global_sequence + 1 : event.global_sequence > 1) ||
                (sequence_seen[index] ? event.sequence != sequences[index] + 1 : event.sequence > 1))
                invalidate("Endpoint Security event sequence gap; cleanup is unconfirmed");
            global_seen = sequence_seen[index] = true;
            global_sequence = event.global_sequence;
            sequences[index] = event.sequence;
            auto actor = find(event.actor);
            if (actor && identity(actor->token) == identity(event.actor)) {
                if (key(actor->token) != key(event.actor)) actor->kill_attempted = false;
                actor->token = event.actor;
            }
            if (event.kind == 1) {
                if ((!actor || !actor->domain) && !spawning) return;
                actor = actor ? actor : ensure(event.actor);
                auto child = ensure(event.target);
                if (audit_token_to_pid(event.actor) == audit_token_to_pid(event.target)) {
                    invalidate("fork event has no distinct child identity");
                    return;
                }
                actor->children.push_back(child);
                // Exited ancestors and prior exec tokens remain indexed until
                // the owning domain drains, so a delayed fork keeps its owner.
                if (actor->domain) assign(child, actor->domain, actor->command);
            } else if (event.kind == 2) {
                if (!actor && !spawning) return;
                actor = actor ? actor : ensure(event.actor);
                if (audit_token_to_pid(event.actor) != audit_token_to_pid(event.target) ||
                    identity(actor->token) != identity(event.actor) || actor->exited) {
                    invalidate("exec event has an inconsistent process identity");
                    return;
                }
                actor->token = event.target;
                actor->kill_attempted = false;
                aliases[identity(event.target)] = actor;
                latest[audit_token_to_pid(event.target)] = actor;
                if (stopping(*actor)) kill(actor);
            } else {
                if (!actor && !spawning) return;
                actor = actor ? actor : ensure(event.actor);
                if (identity(actor->token) != identity(event.actor)) {
                    invalidate("exit event names a superseded exec token");
                    return;
                }
                actor->exited = true;
                actor->wait_status = event.wait_status;
            }
            if (!valid) for (auto &process : processes) kill(process);
            changed.notify_all();
        } catch (...) {
            invalidate("could not retain Endpoint Security lineage");
        }
    }

    void receive_message(const es_message_t *message) noexcept {
        if (message->version < 4) {
            std::lock_guard lock(mutex);
            invalidate("Endpoint Security message lacks sequence evidence");
            return;
        }
        unsigned kind;
        audit_token_t target{};
        int wait_status = 0;
        switch (message->event_type) {
            case ES_EVENT_TYPE_NOTIFY_FORK: kind = 1; target = message->event.fork.child->audit_token; break;
            case ES_EVENT_TYPE_NOTIFY_EXEC: kind = 2; target = message->event.exec.target->audit_token; break;
            case ES_EVENT_TYPE_NOTIFY_EXIT: kind = 3; wait_status = message->event.exit.stat; break;
            default: kind = 0; break;
        }
        receive({kind, message->seq_num, message->global_seq_num,
                 message->process->audit_token, target, wait_status});
    }

    int initialize() {
        if (__builtin_available(macOS 27.0, *)) {
            Observer *observer = this;
            es_new_client_result_t result = es_new_descendants_client(&client, ^(es_client_t *, const es_message_t *message) {
                observer->receive_message(message);
            });
            if (result != ES_NEW_CLIENT_RESULT_SUCCESS) {
                std::snprintf(fault, sizeof(fault), "es_new_descendants_client failed: %d; managed Endpoint Security entitlement required", result);
                return EPERM;
            }
            es_event_type_t events[] = {ES_EVENT_TYPE_NOTIFY_FORK, ES_EVENT_TYPE_NOTIFY_EXEC, ES_EVENT_TYPE_NOTIFY_EXIT};
            if (es_unmute_all_paths(client) != ES_RETURN_SUCCESS || es_subscribe(client, events, 3) != ES_RETURN_SUCCESS) {
                std::snprintf(fault, sizeof(fault), "could not subscribe to complete descendant lifecycle events");
                if (es_delete_client(client) == ES_RETURN_SUCCESS) client = nullptr;
                else invalidate("Endpoint Security initialization cleanup is unconfirmed");
                return EIO;
            }
            return 0;
        }
        std::snprintf(fault, sizeof(fault), "descendant process domains require macOS 27 or newer");
        return ENOTSUP;
    }

    int sync(Clock::time_point deadline) {
#ifdef KODER_MACOS_DOMAIN_TESTING
        if (synthetic) {
            for (;;) {
                Event event;
                {
                    std::lock_guard lock(mutex);
                    if (queued.empty()) return 0;
                    event = queued.front();
                    queued.pop_front();
                }
                receive(event);
            }
        }
#endif
        if (!client) return ENODEV;
        if (__builtin_available(macOS 27.0, *)) {
            struct Barrier { std::mutex mutex; std::condition_variable changed; bool done = false; };
            std::shared_ptr<Barrier> barrier;
            try { barrier = std::make_shared<Barrier>(); }
            catch (...) { return ENOMEM; }
            if (es_sync_client(client, ^{
                    std::lock_guard lock(barrier->mutex);
                    barrier->done = true;
                    barrier->changed.notify_all();
                }) != ES_RETURN_SUCCESS) return EIO;
            std::unique_lock lock(barrier->mutex);
            return barrier->changed.wait_until(lock, deadline, [&] { return barrier->done; }) ? 0 : ETIMEDOUT;
        }
        return ENOTSUP;
    }

    void resolve(Domain &domain, uint64_t domain_id) {
        for (auto &[id, command] : domain.commands) {
            if (!command.pending || !command.pid) continue;
            auto process = latest.find(command.pid);
            // An old EXIT for a reused numeric PID cannot bind the suspended
            // child. If it died before ownership, retain uncertainty instead.
            if (process == latest.end() || process->second->observed_id < command.observation_floor || process->second->exited) continue;
            command.root = process->second;
            assign(command.root, domain_id, id);
            command.pending = false;
            --spawning;
        }
    }

    koder_macos_domain_status status(uint64_t domain_id, uint64_t command_id) {
        auto &domain = domains.at(domain_id);
        koder_macos_domain_status result{};
        result.accepting = domain.accepting;
        result.valid = valid;
        result.last_sequence = global_sequence;
        bool drained = true;
        for (auto &[id, command] : domain.commands) {
            if (command_id && id != command_id) continue;
            result.pending_spawns += command.pending;
            result.stopping |= command.stopping;
            drained &= command.drained;
            if (command_id && command.root) {
                result.exit_observed = command.root->exited;
                result.wait_status = command.root->wait_status;
            }
        }
        for (auto &process : processes)
            if (process->domain == domain_id && (!command_id || process->command == command_id) && !process->exited)
                ++result.active_processes;
        result.quiescent = valid && drained && !result.active_processes && !result.pending_spawns &&
                           (command_id || !domain.accepting);
        return result;
    }

    ~Observer() { if (client) es_delete_client(client); }
};

std::mutex factory_mutex;
std::unique_ptr<Observer> shared_observer;

struct Fds {
    int values[3] = {-1, -1, -1};
    ~Fds() { for (int fd : values) if (fd >= 0) close(fd); }
};

int spawn_suspended([[maybe_unused]] Observer &observer, const koder_macos_spawn_options &options, pid_t *pid) {
    Fds descriptors;
    int supplied[] = {options.stdin_fd, options.stdout_fd, options.stderr_fd};
    for (int index = 0; index < 3; ++index) {
        descriptors.values[index] = fcntl(supplied[index], F_DUPFD_CLOEXEC, 3);
        if (descriptors.values[index] < 0) return errno;
    }
    posix_spawn_file_actions_t actions;
    int result = posix_spawn_file_actions_init(&actions);
    if (result) return result;
    posix_spawnattr_t attributes;
    result = posix_spawnattr_init(&attributes);
    if (result) { posix_spawn_file_actions_destroy(&actions); return result; }
    for (int index = 0; !result && index < 3; ++index)
        result = posix_spawn_file_actions_adddup2(&actions, descriptors.values[index], index);
    if (!result) result = posix_spawn_file_actions_addchdir(&actions, options.cwd);
    if (!result) result = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_START_SUSPENDED | POSIX_SPAWN_CLOEXEC_DEFAULT);
#ifdef KODER_MACOS_DOMAIN_TESTING
    if (!result && observer.synthetic) {
        short flags = 0;
        result = posix_spawnattr_getflags(&attributes, &flags);
        if (!result && flags != (POSIX_SPAWN_START_SUSPENDED | POSIX_SPAWN_CLOEXEC_DEFAULT)) result = EINVAL;
        if (!result) {
            *pid = observer.planned_pid;
            result = observer.planned_error;
            if (*pid && audit_token_to_pid(observer.planned_token) > 0) {
                audit_token_t previous = observer.planned_token;
                previous.val[7] -= 1;
                // Delivery deliberately occurs at the later sync marker.
                // The native syscall only guarantees synchronous enqueueing.
                std::lock_guard lock(observer.mutex);
                observer.queued.push_back({2, UINT64_MAX, UINT64_MAX, previous, observer.planned_token});
            }
            std::unique_lock lock(observer.mutex);
            observer.spawn_entered = true;
            observer.changed.notify_all();
            observer.changed.wait(lock, [&] { return !observer.pause_spawn; });
        }
    } else
#endif
    if (!result) result = posix_spawn(pid, options.executable, &actions, &attributes, options.argv, options.envp);
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    return result;
}
} // namespace

struct koder_macos_domain { Observer *observer; uint64_t id; };

extern "C" uint32_t koder_macos_domain_abi_version(void) { return 1; }

extern "C" int koder_macos_domain_create(koder_macos_domain **out, char *error, size_t size) {
    if (!out) return error_result(EINVAL, "missing domain output", error, size);
    *out = nullptr;
    try {
        std::lock_guard factory(factory_mutex);
        if (!shared_observer) {
            auto observer = std::make_unique<Observer>();
            int result = observer->initialize();
            if (result) {
                error_result(result, observer->fault, error, size);
                if (observer->client) shared_observer = std::move(observer);
                return result;
            }
            shared_observer = std::move(observer);
        }
        auto &observer = *shared_observer;
        std::lock_guard lock(observer.mutex);
        if (!observer.valid) return error_result(EOVERFLOW, observer.fault, error, size);
        uint64_t id = observer.next_domain++;
        auto domain = std::make_unique<koder_macos_domain>(koder_macos_domain{&observer, id});
        observer.domains.emplace(id, Domain{});
        *out = domain.release();
        return error_result(0, "", error, size);
    } catch (...) { return error_result(ENOMEM, "could not allocate process domain", error, size); }
}

extern "C" int koder_macos_domain_admission(koder_macos_domain *handle, int accepting, uint64_t *revision,
                                            char *error, size_t size) {
    if (!handle || !revision) return error_result(EINVAL, "missing process domain or gate revision", error, size);
    auto &observer = *handle->observer;
    if (!accepting) {
        // Closing admission must not wait behind a suspended spawn's barrier.
        std::lock_guard lock(observer.mutex);
        auto &domain = observer.domains.at(handle->id);
        domain.accepting = false;
        *revision = ++domain.gate_revision;
        return error_result(0, "", error, size);
    }
    uint64_t expected_revision = *revision;
    std::lock_guard api(observer.api);
    std::lock_guard lock(observer.mutex);
    auto &domain = observer.domains.at(handle->id);
    *revision = domain.gate_revision;
    if (!observer.valid) return error_result(EOVERFLOW, observer.fault, error, size);
    if (expected_revision != domain.gate_revision)
        return error_result(ESTALE, "queued admission predates a domain closure", error, size);
    if (accepting) for (auto &[id, command] : domain.commands)
        if (command.stopping && !command.drained)
            return error_result(EBUSY, "previous command stop remains unconfirmed", error, size);
    domain.accepting = accepting != 0;
    return error_result(0, "", error, size);
}

extern "C" int koder_macos_domain_spawn(koder_macos_domain *handle, const koder_macos_spawn_options *options,
                                         koder_macos_spawn_result *out, char *error, size_t size) {
    if (out) *out = {};
    if (!handle || !options || !out || !options->executable || options->executable[0] != '/' ||
        !options->cwd || options->cwd[0] != '/' || !options->argv || !options->argv[0] || !options->envp || !options->timeout_ms)
        return error_result(EINVAL, "invalid controlled spawn options", error, size);
    auto &observer = *handle->observer;
    const uint64_t requested_revision = options->gate_revision;
    {
        std::lock_guard lock(observer.mutex);
        auto &domain = observer.domains.at(handle->id);
        if (!observer.valid) return error_result(EOVERFLOW, observer.fault, error, size);
        if (requested_revision != domain.gate_revision)
            return error_result(ESTALE, "queued spawn predates a domain closure", error, size);
        if (!domain.accepting) return error_result(EBUSY, "process domain admission is closed", error, size);
    }
#ifdef KODER_MACOS_DOMAIN_TESTING
    if (observer.synthetic) {
        std::unique_lock lock(observer.mutex);
        observer.queue_entered = true;
        observer.changed.notify_all();
        observer.changed.wait(lock, [&] { return !observer.pause_queue; });
    }
#endif
    std::lock_guard api(observer.api);
    uint64_t command_id;
    try {
        {
            std::lock_guard lock(observer.mutex);
            auto &domain = observer.domains.at(handle->id);
            if (!observer.valid) return error_result(EOVERFLOW, observer.fault, error, size);
            if (requested_revision != domain.gate_revision)
                return error_result(ESTALE, "queued spawn predates a domain closure", error, size);
            if (!domain.accepting) return error_result(EBUSY, "process domain admission is closed", error, size);
            command_id = observer.next_command++;
            domain.commands.emplace(command_id, Command{});
            domain.commands.at(command_id).observation_floor = observer.next_process;
            ++observer.spawning;
        }
        pid_t pid = 0;
        int spawned = spawn_suspended(observer, *options, &pid);
        {
            std::lock_guard lock(observer.mutex);
            if (!pid) {
                --observer.spawning;
                observer.domains.at(handle->id).commands.erase(command_id);
                return error_result(spawned ? spawned : EIO, "posix_spawn did not return a child", error, size);
            }
            observer.domains.at(handle->id).commands.at(command_id).pid = pid;
            out->command_id = command_id;
            out->pid = pid;
        }
        int synced = observer.sync(Clock::now() + std::chrono::milliseconds(options->timeout_ms));
        std::lock_guard lock(observer.mutex);
        auto &domain = observer.domains.at(handle->id);
        observer.resolve(domain, handle->id);
        auto &command = domain.commands.at(command_id);
        if (!command.root) {
            command.stopping = true;
            domain.accepting = false;
            return error_result(synced ? synced : EPROTO, "spawned PID retained without synchronized audit-token ownership", error, size);
        }
        out->owned = 1;
        out->exit_observed = command.root->exited;
        out->wait_status = command.root->wait_status;
        int result = spawned ? spawned : synced ? synced : !observer.valid ? EOVERFLOW :
                     !domain.accepting || command.root->exited ? ECANCELED :
                     requested_revision != domain.gate_revision ? ESTALE : 0;
        if (!result) result = observer.signal_token(command.root->token, SIGCONT);
        if (result) {
            command.stopping = true;
            domain.accepting = false;
            observer.kill(command.root);
            return error_result(result, observer.valid ? "controlled spawn remains owned but was not resumed" : observer.fault, error, size);
        }
        out->resumed = 1;
        return error_result(0, "", error, size);
    } catch (...) {
        std::lock_guard lock(observer.mutex);
        observer.invalidate("controlled spawn failed while responsibility was retained");
        return error_result(ENOMEM, observer.fault, error, size);
    }
}

extern "C" int koder_macos_domain_stop(koder_macos_domain *handle, uint64_t command_id, uint32_t timeout_ms,
                                        char *error, size_t size) {
    if (!handle || !timeout_ms) return error_result(EINVAL, "invalid process-domain stop", error, size);
    auto &observer = *handle->observer;
    {
        std::lock_guard lock(observer.mutex);
        auto &domain = observer.domains.at(handle->id);
        if (command_id && !domain.commands.count(command_id)) return error_result(ENOENT, "unknown command", error, size);
        domain.accepting = false;
        ++domain.gate_revision;
        for (auto &[id, command] : domain.commands)
            if (!command_id || id == command_id) command.stopping = true;
    }
    auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    std::unique_lock api(observer.api, std::defer_lock);
    if (!api.try_lock_until(deadline))
        return error_result(ETIMEDOUT, "in-flight spawn or synchronization still owns the domain", error, size);
    {
        std::lock_guard lock(observer.mutex);
        auto &domain = observer.domains.at(handle->id);
        if (command_id && !domain.commands.count(command_id)) return error_result(ENOENT, "unknown command", error, size);
        domain.accepting = false;
        for (auto &[id, command] : domain.commands)
            if (!command_id || id == command_id) command.stopping = true;
        observer.resolve(domain, handle->id);
        for (auto &process : observer.processes)
            if (process->domain == handle->id && (!command_id || process->command == command_id)) observer.kill(process);
    }
    for (;;) {
        int result = observer.sync(deadline);
        if (result) return error_result(result, "Endpoint Security synchronization did not finish", error, size);
        std::unique_lock lock(observer.mutex);
        auto &domain = observer.domains.at(handle->id);
        observer.resolve(domain, handle->id);
        if (!observer.valid) return error_result(EOVERFLOW, observer.fault, error, size);
        auto status = observer.status(handle->id, command_id);
        if (!status.active_processes && !status.pending_spawns) {
            for (auto &[id, command] : domain.commands)
                if (!command_id || id == command_id) command.drained = true;
            return error_result(0, "", error, size);
        }
        uint64_t previous = observer.global_sequence;
        if (!observer.changed.wait_until(lock, deadline, [&] { return !observer.valid || observer.global_sequence != previous; }))
            return error_result(ETIMEDOUT, "descendant exits remain unconfirmed", error, size);
    }
}

extern "C" int koder_macos_domain_status_read(koder_macos_domain *handle, uint64_t command_id,
                                               koder_macos_domain_status *out, char *error, size_t size) {
    if (!handle || !out) return error_result(EINVAL, "missing process-domain status output", error, size);
    auto &observer = *handle->observer;
    std::lock_guard api(observer.api);
    int result = observer.sync(Clock::now() + std::chrono::seconds(5));
    if (result) return error_result(result, "Endpoint Security synchronization did not finish", error, size);
    std::lock_guard lock(observer.mutex);
    if (command_id && !observer.domains.at(handle->id).commands.count(command_id))
        return error_result(ENOENT, "unknown command", error, size);
    *out = observer.status(handle->id, command_id);
    return error_result(0, "", error, size);
}

extern "C" int koder_macos_domain_close(koder_macos_domain *handle, char *error, size_t size) {
    if (!handle) return error_result(EINVAL, "missing process domain", error, size);
    std::lock_guard factory(factory_mutex);
    auto &observer = *handle->observer;
    std::unique_lock api(observer.api);
    int result = observer.sync(Clock::now() + std::chrono::seconds(5));
    if (result) return error_result(result, "Endpoint Security synchronization did not finish", error, size);
    bool last;
    {
        std::lock_guard lock(observer.mutex);
        if (!observer.status(handle->id, 0).quiescent)
            return error_result(EBUSY, "process-domain responsibility is not confirmed drained", error, size);
        last = observer.domains.size() == 1;
    }
    if (last && observer.client) {
        if (es_delete_client(observer.client) != ES_RETURN_SUCCESS)
            return error_result(EIO, "Endpoint Security client deletion is unconfirmed", error, size);
        observer.client = nullptr;
    }
    {
        std::lock_guard lock(observer.mutex);
        if (!observer.status(handle->id, 0).quiescent)
            return error_result(EOVERFLOW, "events invalidated process-domain close evidence", error, size);
        observer.domains.erase(handle->id);
        auto owned = [&](const auto &process) { return process->domain == handle->id; };
        std::erase_if(observer.aliases, [&](const auto &item) { return owned(item.second); });
        std::erase_if(observer.latest, [&](const auto &item) { return owned(item.second); });
        std::erase_if(observer.processes, owned);
    }
    delete handle;
    api.unlock();
    if (last) shared_observer.reset();
    return error_result(0, "", error, size);
}

#ifdef KODER_MACOS_DOMAIN_TESTING
extern "C" int koder_macos_test_create(koder_macos_domain **out) {
    {
        std::lock_guard factory(factory_mutex);
        if (!shared_observer) {
            shared_observer = std::make_unique<Observer>();
            shared_observer->synthetic = true;
        }
        if (!shared_observer->synthetic) return EBUSY;
    }
    return koder_macos_domain_create(out, nullptr, 0);
}

extern "C" int koder_macos_test_event_send(koder_macos_domain *handle, const koder_macos_test_event *source, int queued) {
    if (!handle || !handle->observer->synthetic || !source) return EINVAL;
    Event event{source->kind, source->sequence, source->global_sequence, {}, {}, source->wait_status};
    std::copy(std::begin(source->actor), std::end(source->actor), event.actor.val);
    std::copy(std::begin(source->target), std::end(source->target), event.target.val);
    if (queued) {
        std::lock_guard lock(handle->observer->mutex);
        handle->observer->queued.push_back(event);
    } else handle->observer->receive(event);
    return 0;
}

extern "C" int koder_macos_test_spawn_plan(koder_macos_domain *handle, int32_t pid, int result, const uint32_t token[8]) {
    if (!handle || !handle->observer->synthetic) return EINVAL;
    handle->observer->planned_pid = pid;
    handle->observer->planned_error = result;
    std::copy(token, token + 8, handle->observer->planned_token.val);
    return 0;
}

extern "C" int koder_macos_test_signals(koder_macos_domain *handle, uint32_t *tokens, int32_t *signals, size_t capacity) {
    if (!handle || !handle->observer->synthetic) return -1;
    std::lock_guard lock(handle->observer->mutex);
    auto &recorded = handle->observer->signals;
    for (size_t index = 0; index < std::min(capacity, recorded.size()); ++index) {
        std::copy(recorded[index].first.begin(), recorded[index].first.end(), tokens + index * 8);
        signals[index] = recorded[index].second;
    }
    return static_cast<int>(recorded.size());
}

extern "C" int koder_macos_test_signal_behavior(koder_macos_domain *handle, int result, int automatic_exit) {
    if (!handle || !handle->observer->synthetic) return EINVAL;
    handle->observer->next_signal_error = result;
    handle->observer->automatic_exit = automatic_exit;
    return 0;
}

extern "C" int koder_macos_test_spawn_pause(koder_macos_domain *handle, int pause) {
    if (!handle || !handle->observer->synthetic) return EINVAL;
    std::lock_guard lock(handle->observer->mutex);
    handle->observer->pause_spawn = pause != 0;
    handle->observer->changed.notify_all();
    return 0;
}

extern "C" int koder_macos_test_spawn_entered(koder_macos_domain *handle) {
    if (!handle || !handle->observer->synthetic) return 0;
    std::lock_guard lock(handle->observer->mutex);
    return handle->observer->spawn_entered;
}

extern "C" int koder_macos_test_queue_pause(koder_macos_domain *handle, int pause) {
    if (!handle || !handle->observer->synthetic) return EINVAL;
    std::lock_guard lock(handle->observer->mutex);
    handle->observer->pause_queue = pause != 0;
    handle->observer->changed.notify_all();
    return 0;
}

extern "C" int koder_macos_test_queue_entered(koder_macos_domain *handle) {
    if (!handle || !handle->observer->synthetic) return 0;
    std::lock_guard lock(handle->observer->mutex);
    return handle->observer->queue_entered;
}
#endif
