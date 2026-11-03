/* Optional Python entry point linked with the in-process macOS control ABI. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <errno.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "runtime_config.h"

static int process_setid_scope_approved = 0;

int koder_macos_runtime_scope_approved(void) {
    return process_setid_scope_approved;
}

static void checked(PyStatus status, PyConfig *config) {
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(config);
        Py_ExitStatusException(status);
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--koder-allow-process-setid-restriction") == 0) {
        process_setid_scope_approved = 1;
        memmove(argv + 1, argv + 2, (size_t)(argc - 1) * sizeof(char *));
        --argc;
    }
    if (argc >= 3 && strcmp(argv[1], "--koder-session") == 0) {
        if (setsid() < 0 || (isatty(STDIN_FILENO) && ioctl(STDIN_FILENO, TIOCSCTTY, 0) < 0)) {
            fprintf(stderr, "Unable to establish controlled terminal session: %s\n", strerror(errno));
            return 126;
        }
        execv(argv[2], argv + 2);
        fprintf(stderr, "Unable to execute controlled command: %s\n", strerror(errno));
        return 127;
    }
    if (dlopen(KODER_PYTHON_LIBRARY, RTLD_NOW | RTLD_GLOBAL) == NULL) {
        fprintf(stderr, "Unable to load the selected Python runtime: %s\n", dlerror());
        return 126;
    }
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    checked(PyConfig_SetBytesArgv(&config, argc, argv), &config);
    checked(PyConfig_SetBytesString(&config, &config.base_prefix, KODER_PYTHON_HOME), &config);
    checked(PyConfig_SetBytesString(&config, &config.base_exec_prefix, KODER_PYTHON_HOME), &config);
    checked(PyConfig_SetBytesString(&config, &config.prefix, KODER_PYTHON_PREFIX), &config);
    checked(PyConfig_SetBytesString(&config, &config.exec_prefix, KODER_PYTHON_PREFIX), &config);
    config.module_search_paths_set = 1;
    for (size_t i = 0; koder_module_paths[i] != NULL; ++i) {
        wchar_t *path = Py_DecodeLocale(koder_module_paths[i], NULL);
        if (path == NULL) {
            checked(PyStatus_NoMemory(), &config);
        }
        PyStatus status = PyWideStringList_Append(&config.module_search_paths, path);
        PyMem_RawFree(path);
        checked(status, &config);
    }
    checked(Py_InitializeFromConfig(&config), &config);
    PyConfig_Clear(&config);
    return Py_RunMain();
}
