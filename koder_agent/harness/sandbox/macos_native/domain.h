#ifndef KODER_MACOS_DOMAIN_H
#define KODER_MACOS_DOMAIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct koder_macos_domain koder_macos_domain;
uint32_t koder_macos_domain_abi_version(void);

typedef struct {
    const char *executable;
    const char *cwd;
    char *const *argv;
    char *const *envp;
    int32_t stdin_fd;
    int32_t stdout_fd;
    int32_t stderr_fd;
    uint32_t timeout_ms;
    uint64_t gate_revision;
} koder_macos_spawn_options;

typedef struct {
    uint64_t command_id;
    int32_t pid;
    int32_t owned;
    int32_t resumed;
    int32_t exit_observed;
    int32_t wait_status;
} koder_macos_spawn_result;

typedef struct {
    uint64_t active_processes;
    uint64_t pending_spawns;
    uint64_t last_sequence;
    int32_t accepting;
    int32_t stopping;
    int32_t valid;
    int32_t quiescent;
    int32_t exit_observed;
    int32_t wait_status;
} koder_macos_domain_status;

/* One descendants ES observer is shared by all domains in this process.
 * Requires macOS 27+ and the managed Endpoint Security client entitlement.
 * Creation never asks for TCC or root. Admission starts closed.
 * Functions return 0 or an errno value and write a bounded diagnostic.
 * The caller must not close a handle concurrently with another call on it.
 */
int koder_macos_domain_create(koder_macos_domain **out, char *error, size_t error_size);
/* Closing increments and returns the gate revision immediately. Opening uses
 * the caller's captured revision and rejects stale queued opens with ESTALE.
 */
int koder_macos_domain_admission(koder_macos_domain *, int accepting, uint64_t *revision,
                                 char *error, size_t error_size);

/* Descriptors are borrowed. All three are duplicated explicitly, including
 * same-fd mappings; every other child descriptor is closed by spawn flags.
 * Capture gate_revision before scheduling the call; stale queued requests
 * cannot acquire a newer admission or resume under a reopened gate.
 * The caller must not reap the returned PID until owned is set. A nonzero
 * return with a PID/command_id retains responsibility in this domain.
 * A successful spawn is owned and resumed; waitpid/reaping remains the caller's.
 */
int koder_macos_domain_spawn(koder_macos_domain *, const koder_macos_spawn_options *,
                             koder_macos_spawn_result *, char *error, size_t error_size);

/* command_id == 0 selects the whole domain. Stop always closes admission.
 * Only NOTIFY_EXIT plus a completed ES barrier and uninterrupted event
 * sequences can confirm quiescence. ESRCH from a token signal is not an exit.
 * Failure retains the client, lineage and all uncertain responsibility.
 */
int koder_macos_domain_stop(koder_macos_domain *, uint64_t command_id, uint32_t timeout_ms,
                            char *error, size_t error_size);
int koder_macos_domain_status_read(koder_macos_domain *, uint64_t command_id,
                                   koder_macos_domain_status *, char *error, size_t error_size);
int koder_macos_domain_close(koder_macos_domain *, char *error, size_t error_size);

#ifdef KODER_MACOS_DOMAIN_TESTING
/* Synthetic seams are absent from the production binary. They never create
 * an ES client, spawn a process, or send an OS signal. UINT64_MAX sequences
 * request the next synthetic event number.
 */
typedef struct {
    uint32_t kind; /* 1 fork, 2 exec, 3 exit */
    uint64_t sequence;
    uint64_t global_sequence;
    uint32_t actor[8];
    uint32_t target[8];
    int32_t wait_status;
} koder_macos_test_event;
int koder_macos_test_create(koder_macos_domain **out);
int koder_macos_test_event_send(koder_macos_domain *, const koder_macos_test_event *, int queued);
int koder_macos_test_spawn_plan(koder_macos_domain *, int32_t pid, int spawn_error,
                               const uint32_t token[8]);
int koder_macos_test_signals(koder_macos_domain *, uint32_t *tokens, int32_t *signals, size_t capacity);
int koder_macos_test_signal_behavior(koder_macos_domain *, int signal_error, int automatic_exit);
int koder_macos_test_spawn_pause(koder_macos_domain *, int pause);
int koder_macos_test_spawn_entered(koder_macos_domain *);
int koder_macos_test_queue_pause(koder_macos_domain *, int pause);
int koder_macos_test_queue_entered(koder_macos_domain *);
#endif

#ifdef __cplusplus
}
#endif
#endif
