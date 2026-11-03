#include "domain.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <signal.h>
#include <string>
#include <thread>
#include <vector>

using Token = std::array<uint32_t, 8>;

Token token(uint32_t pid, uint32_t version) {
    return {501, 501, 20, 501, 20, pid, 12, version};
}

struct Fixture {
    koder_macos_domain *domain = nullptr;
    char error[512]{};
    uint64_t revision = 0;

    Fixture() {
        assert(koder_macos_domain_abi_version() == 1);
        assert(koder_macos_test_create(&domain) == 0);
        assert(koder_macos_domain_admission(domain, 1, &revision, error, sizeof(error)) == 0);
    }

    koder_macos_spawn_result spawn(Token value, int expected = 0, int native_error = 0) {
        assert(koder_macos_test_spawn_plan(domain, value[5], native_error, value.data()) == 0);
        char command[] = "synthetic";
        char *argv[] = {command, nullptr};
        char *envp[] = {nullptr};
        koder_macos_spawn_options options{"/synthetic", "/", argv, envp, 0, 1, 2, 1000, revision};
        koder_macos_spawn_result result{};
        int actual = koder_macos_domain_spawn(domain, &options, &result, error, sizeof(error));
        if (actual != expected) std::cerr << error << " code=" << actual << "\n";
        assert(actual == expected);
        return result;
    }

    void event(unsigned kind, Token actor, Token target = {}, bool queued = false,
               uint64_t sequence = UINT64_MAX, uint64_t global = UINT64_MAX) {
        koder_macos_test_event value{};
        value.kind = kind;
        value.sequence = sequence;
        value.global_sequence = global;
        std::copy(actor.begin(), actor.end(), value.actor);
        std::copy(target.begin(), target.end(), value.target);
        value.wait_status = 9;
        assert(koder_macos_test_event_send(domain, &value, queued) == 0);
    }

    koder_macos_domain_status status(uint64_t command = 0) {
        koder_macos_domain_status result{};
        assert(koder_macos_domain_status_read(domain, command, &result, error, sizeof(error)) == 0);
        return result;
    }

    std::vector<std::pair<Token, int>> signals() {
        std::array<uint32_t, 8 * 32> tokens{};
        std::array<int32_t, 32> values{};
        int count = koder_macos_test_signals(domain, tokens.data(), values.data(), 32);
        assert(count >= 0 && count <= 32);
        std::vector<std::pair<Token, int>> result;
        for (int index = 0; index < count; ++index) {
            Token value;
            std::copy_n(tokens.data() + index * 8, 8, value.begin());
            result.emplace_back(value, values[index]);
        }
        return result;
    }

    void automatic_exit() { assert(koder_macos_test_signal_behavior(domain, 0, 1) == 0); }

    void stop(uint64_t command = 0) {
        int result = koder_macos_domain_stop(domain, command, 1000, error, sizeof(error));
        if (result) std::cerr << error << " code=" << result << "\n";
        assert(result == 0);
    }

    void close() {
        assert(koder_macos_domain_close(domain, error, sizeof(error)) == 0);
        domain = nullptr;
    }
};

void suspended_spawn() {
    Fixture fixture;
    auto value = token(101, 3);
    auto result = fixture.spawn(value);
    assert(result.command_id && result.pid == 101 && result.owned && result.resumed);
    auto signals = fixture.signals();
    assert(signals.size() == 1 && signals[0] == std::make_pair(value, SIGCONT));
    for (int fd = 0; fd < 3; ++fd) assert(fcntl(fd, F_GETFD) >= 0);
    assert(fixture.status().active_processes == 1);
    fixture.automatic_exit();
    fixture.stop();
    assert(fixture.status().quiescent);
    assert(fixture.status(result.command_id).exit_observed);
    fixture.close();
}

void late_fork_and_exec() {
    Fixture fixture;
    auto parent = token(101, 3), child = token(102, 4), child_exec = token(102, 5), late = token(103, 6);
    fixture.spawn(parent);
    fixture.event(1, parent, child);
    fixture.event(2, child, child_exec);
    fixture.event(3, parent, {}, true);
    fixture.event(1, parent, late, true);
    fixture.automatic_exit();
    fixture.stop();
    bool child_killed = false, late_killed = false;
    for (auto &[value, signal] : fixture.signals()) {
        assert(!(value == child && signal == SIGKILL));
        child_killed |= value == child_exec && signal == SIGKILL;
        late_killed |= value == late && signal == SIGKILL;
    }
    assert(child_killed && late_killed && fixture.status().quiescent);
    fixture.close();
}

void exec_after_esrch() {
    Fixture fixture;
    auto before = token(101, 3), after = token(101, 4);
    fixture.spawn(before);
    assert(koder_macos_test_signal_behavior(fixture.domain, ESRCH, 1) == 0);
    fixture.event(2, before, after, true);
    fixture.stop();
    auto signals = fixture.signals();
    assert(signals.size() == 3);
    assert(signals[1] == std::make_pair(before, SIGKILL));
    assert(signals[2] == std::make_pair(after, SIGKILL));
    assert(fixture.status().quiescent);
    fixture.close();
}

void esrch_is_not_exit() {
    Fixture fixture;
    fixture.spawn(token(101, 3));
    assert(koder_macos_test_signal_behavior(fixture.domain, ESRCH, 0) == 0);
    assert(koder_macos_domain_stop(fixture.domain, 0, 10, fixture.error, sizeof(fixture.error)) == ETIMEDOUT);
    auto status = fixture.status();
    assert(status.active_processes == 1 && !status.quiescent && !status.accepting);
    assert(koder_macos_domain_close(fixture.domain, fixture.error, sizeof(fixture.error)) == EBUSY);
}

void sequence_gap(bool global) {
    Fixture fixture;
    auto parent = token(101, 3);
    fixture.spawn(parent);
    fixture.event(3, parent, {}, false, global ? 0 : 3, global ? 7 : 1);
    auto status = fixture.status();
    assert(!status.valid && !status.quiescent && !status.accepting);
    assert(koder_macos_domain_stop(fixture.domain, 0, 10, fixture.error, sizeof(fixture.error)) == EOVERFLOW);
    assert(koder_macos_domain_admission(fixture.domain, 1, &fixture.revision, fixture.error, sizeof(fixture.error)) == EOVERFLOW);
    assert(koder_macos_domain_close(fixture.domain, fixture.error, sizeof(fixture.error)) == EBUSY);
}

void domain_isolation() {
    Fixture left, right;
    auto left_token = token(101, 3), right_token = token(201, 4);
    left.spawn(left_token);
    auto right_command = right.spawn(right_token);
    left.event(1, token(999, 3), token(998, 4));
    left.automatic_exit();
    left.stop();
    assert(right.status(right_command.command_id).active_processes == 1);
    for (auto &[value, signal] : left.signals())
        if (signal == SIGKILL) assert(value == left_token);
    left.close();
    auto child = token(202, 5);
    right.event(1, right_token, child);
    right.stop();
    assert(right.status().quiescent);
    right.close();
}

void spawn_error_retains_ownership() {
    Fixture fixture;
    auto value = token(101, 3);
    auto result = fixture.spawn(value, EPERM, EPERM);
    assert(result.pid == 101 && result.command_id && result.owned && !result.resumed);
    assert(fixture.status().active_processes == 1);
    for (auto &[token, signal] : fixture.signals()) assert(signal != SIGCONT);
    fixture.event(3, value);
    fixture.stop();
    fixture.close();
}

void missing_token_retains_pid(bool stale_exit = false) {
    Fixture fixture;
    if (stale_exit) fixture.event(3, token(101, 2), {}, true);
    Token absent{};
    assert(koder_macos_test_spawn_plan(fixture.domain, 101, 0, absent.data()) == 0);
    char value[] = "synthetic";
    char *argv[] = {value, nullptr}, *envp[] = {nullptr};
    koder_macos_spawn_options options{"/synthetic", "/", argv, envp, 0, 1, 2, 100, fixture.revision};
    koder_macos_spawn_result result{};
    assert(koder_macos_domain_spawn(fixture.domain, &options, &result, fixture.error, sizeof(fixture.error)) == EPROTO);
    assert(result.pid == 101 && result.command_id && !result.owned && !result.resumed);
    assert(fixture.status().pending_spawns == 1 && fixture.signals().empty());
    assert(koder_macos_domain_close(fixture.domain, fixture.error, sizeof(fixture.error)) == EBUSY);
}

void revoke_during_spawn() {
    Fixture fixture;
    auto value = token(101, 3);
    assert(koder_macos_test_spawn_pause(fixture.domain, 1) == 0);
    koder_macos_spawn_result result{};
    std::thread spawn([&] { result = fixture.spawn(value, ECANCELED); });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!koder_macos_test_spawn_entered(fixture.domain)) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    assert(koder_macos_domain_admission(fixture.domain, 0, &fixture.revision, fixture.error, sizeof(fixture.error)) == 0);
    assert(koder_macos_domain_stop(fixture.domain, 0, 10, fixture.error, sizeof(fixture.error)) == ETIMEDOUT);
    fixture.automatic_exit();
    assert(koder_macos_test_spawn_pause(fixture.domain, 0) == 0);
    spawn.join();
    assert(result.owned && !result.resumed && result.pid == 101);
    for (auto &[token, signal] : fixture.signals()) assert(signal != SIGCONT);
    fixture.stop();
    fixture.close();
}

void changed_credentials_preserve_lineage() {
    Fixture fixture;
    auto parent = token(101, 3), changed = parent, child = token(102, 4);
    fixture.spawn(parent);
    changed[2] = 25;
    fixture.event(1, changed, child);
    fixture.automatic_exit();
    fixture.stop();
    bool parent_seen = false, child_seen = false;
    for (auto &[value, signal] : fixture.signals()) {
        parent_seen |= value == changed && signal == SIGKILL;
        child_seen |= value == child && signal == SIGKILL;
    }
    assert(parent_seen && child_seen);
    fixture.close();
}

void stale_open_after_closure() {
    Fixture fixture;
    auto value = token(101, 3);
    assert(koder_macos_test_spawn_pause(fixture.domain, 1) == 0);
    std::thread spawning([&] { fixture.spawn(value, ECANCELED); });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!koder_macos_test_spawn_entered(fixture.domain)) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    uint64_t stale_revision = fixture.revision;
    int opened = 0;
    char open_error[512]{};
    std::thread delayed_open([&] {
        opened = koder_macos_domain_admission(fixture.domain, 1, &stale_revision, open_error, sizeof(open_error));
    });
    assert(koder_macos_domain_admission(fixture.domain, 0, &fixture.revision, fixture.error, sizeof(fixture.error)) == 0);
    fixture.automatic_exit();
    assert(koder_macos_test_spawn_pause(fixture.domain, 0) == 0);
    spawning.join();
    delayed_open.join();
    assert(opened == ESTALE && stale_revision == fixture.revision && !fixture.status().accepting);
    fixture.stop();
    assert(koder_macos_domain_admission(fixture.domain, 1, &stale_revision, open_error, sizeof(open_error)) == ESTALE);
    fixture.close();
}

void queued_spawn_after_reopen() {
    Fixture fixture;
    auto value = token(101, 3);
    assert(koder_macos_test_queue_pause(fixture.domain, 1) == 0);
    koder_macos_spawn_result result{};
    std::thread queued([&] { result = fixture.spawn(value, ESTALE); });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!koder_macos_test_queue_entered(fixture.domain)) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    fixture.stop();
    assert(koder_macos_domain_admission(fixture.domain, 0, &fixture.revision, fixture.error, sizeof(fixture.error)) == 0);
    assert(koder_macos_domain_admission(fixture.domain, 1, &fixture.revision, fixture.error, sizeof(fixture.error)) == 0);
    assert(koder_macos_test_queue_pause(fixture.domain, 0) == 0);
    queued.join();
    assert(!result.pid && !result.command_id && !result.owned && !result.resumed);
    assert(fixture.signals().empty() && fixture.status().pending_spawns == 0);
    auto current = fixture.spawn(value);
    assert(current.owned && current.resumed);
    fixture.automatic_exit();
    fixture.stop();
    fixture.close();
}

int main(int argc, char **argv) {
    assert(argc == 2);
    std::string scenario = argv[1];
    if (scenario == "suspended_spawn") suspended_spawn();
    else if (scenario == "late_fork_and_exec") late_fork_and_exec();
    else if (scenario == "exec_after_esrch") exec_after_esrch();
    else if (scenario == "esrch_is_not_exit") esrch_is_not_exit();
    else if (scenario == "global_gap") sequence_gap(true);
    else if (scenario == "type_gap") sequence_gap(false);
    else if (scenario == "domain_isolation") domain_isolation();
    else if (scenario == "spawn_error_retains_ownership") spawn_error_retains_ownership();
    else if (scenario == "missing_token_retains_pid") missing_token_retains_pid();
    else if (scenario == "old_exit_cannot_bind_spawn") missing_token_retains_pid(true);
    else if (scenario == "revoke_during_spawn") revoke_during_spawn();
    else if (scenario == "changed_credentials") changed_credentials_preserve_lineage();
    else if (scenario == "stale_open_after_closure") stale_open_after_closure();
    else if (scenario == "queued_spawn_after_reopen") queued_spawn_after_reopen();
    else return 2;
    std::cout << "PASS " << scenario << "\n";
}
