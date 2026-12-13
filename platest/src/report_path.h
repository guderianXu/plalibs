#ifndef PLATEST_REPORT_PATH_H
#define PLATEST_REPORT_PATH_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Compare destinations without creating or truncating either file. Existing
 * objects use filesystem identity. New files use parent identity and leaf. */
typedef enum pt_path_relation {
    PT_PATH_DISTINCT,
    PT_PATH_SAME,
    PT_PATH_UNCHECKED
} pt_path_relation;

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <wchar.h>

static wchar_t *pt_utf8_path(const char *path) {
    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    wchar_t *wide;
    if (count <= 0 || (size_t)count > (size_t)-1 / sizeof(*wide)) return NULL;
    wide = (wchar_t *)malloc((size_t)count * sizeof(*wide));
    if (wide && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, count)) {
        free(wide);
        return NULL;
    }
    return wide;
}

static FILE *pt_open_path(const char *path, const char *mode) {
    wchar_t *wide = pt_utf8_path(path);
    FILE *file = wide ? _wfopen(wide, mode[0] == 'w' ? L"wb" : L"rb") : NULL;
    free(wide);
    return file;
}

static wchar_t *pt_full_path(const char *path, wchar_t **leaf) {
    wchar_t *wide = pt_utf8_path(path), *full = NULL;
    if (wide) {
        DWORD capacity = GetFullPathNameW(wide, 0, NULL, NULL);
        if (capacity && (size_t)capacity <= (size_t)-1 / sizeof(*full)) {
            full = (wchar_t *)malloc((size_t)capacity * sizeof(*full));
            if (full) {
                DWORD written = GetFullPathNameW(wide, capacity, full, leaf);
                if (!written || written >= capacity) {
                    free(full);
                    full = NULL;
                }
            }
        }
        free(wide);
    }
    return full;
}

static int pt_file_id(const wchar_t *path, BY_HANDLE_FILE_INFORMATION *id, DWORD flags) {
    HANDLE handle = CreateFileW(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | flags, NULL);
    int ok;
    if (handle == INVALID_HANDLE_VALUE) return 0;
    ok = GetFileInformationByHandle(handle, id) != 0;
    CloseHandle(handle);
    return ok;
}

static int pt_equal_id(const BY_HANDLE_FILE_INFORMATION *a, const BY_HANDLE_FILE_INFORMATION *b) {
    if (!(a->nFileIndexHigh || a->nFileIndexLow)) return 0;
    return a->dwVolumeSerialNumber == b->dwVolumeSerialNumber &&
           a->nFileIndexHigh == b->nFileIndexHigh && a->nFileIndexLow == b->nFileIndexLow;
}

static int pt_parent_id(wchar_t *full, wchar_t *leaf, BY_HANDLE_FILE_INFORMATION *id) {
    wchar_t *end = leaf;
    wchar_t saved;
    int ok;
    /* Strip the final separator except when it belongs to a drive root. */
    if (end > full + 1 && end[-2] != L':') --end;
    saved = *end;
    *end = L'\0';
    ok = pt_file_id(full, id, 0);
    *end = saved;
    return ok;
}

static pt_path_relation pt_compare_paths(const char *left, const char *right) {
    wchar_t *leaf_a = NULL, *leaf_b = NULL;
    wchar_t *a = pt_full_path(left, &leaf_a), *b = pt_full_path(right, &leaf_b);
    pt_path_relation relation = PT_PATH_UNCHECKED;
    if (a && b) {
        BY_HANDLE_FILE_INFORMATION id_a, id_b;
        const int exists_a = pt_file_id(a, &id_a, 0), exists_b = pt_file_id(b, &id_b, 0);
        relation = PT_PATH_DISTINCT;
        if (CompareStringOrdinal(a, -1, b, -1, TRUE) == CSTR_EQUAL ||
            (exists_a && exists_b && pt_equal_id(&id_a, &id_b))) {
            relation = PT_PATH_SAME;
        } else if ((!exists_a && pt_file_id(a, &id_a, FILE_FLAG_OPEN_REPARSE_POINT)) ||
                   (!exists_b && pt_file_id(b, &id_b, FILE_FLAG_OPEN_REPARSE_POINT))) {
            /* A dangling or inaccessible reparse target could become writable
             * after the other report is created. */
            relation = PT_PATH_UNCHECKED;
        } else if ((!exists_a || !exists_b) && leaf_a && leaf_b &&
                   CompareStringOrdinal(leaf_a, -1, leaf_b, -1, TRUE) == CSTR_EQUAL &&
                   pt_parent_id(a, leaf_a, &id_a) && pt_parent_id(b, leaf_b, &id_b) &&
                   pt_equal_id(&id_a, &id_b)) {
            relation = PT_PATH_SAME;
        }
    }
    free(a);
    free(b);
    return relation;
}
#else
static FILE *pt_open_path(const char *path, const char *mode) { return fopen(path, mode); }

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>

static int pt_parent_info(const char *path, const char *slash, struct stat *info) {
    size_t size;
    char *parent;
    int ok;
    if (!slash) return stat(".", info) == 0;
    size = (size_t)(slash - path) + 1;
    parent = (char *)malloc(size + 1);
    if (!parent) return -1;
    memcpy(parent, path, size);
    parent[size] = '\0';
    ok = stat(parent, info) == 0;
    free(parent);
    return ok;
}

static pt_path_relation pt_compare_paths(const char *left, const char *right) {
    struct stat a, b;
    const char *slash_a = strrchr(left, '/'), *slash_b = strrchr(right, '/');
    const int exists_a = stat(left, &a) == 0, exists_b = stat(right, &b) == 0;
    int parent_a, parent_b;
    if (strcmp(left, right) == 0) return PT_PATH_SAME;
    if (exists_a && exists_b)
        return a.st_dev == b.st_dev && a.st_ino == b.st_ino ? PT_PATH_SAME : PT_PATH_DISTINCT;
    if ((!exists_a && lstat(left, &a) == 0) || (!exists_b && lstat(right, &b) == 0))
        return PT_PATH_UNCHECKED;
    if (strcmp(slash_a ? slash_a + 1 : left, slash_b ? slash_b + 1 : right) != 0)
        return PT_PATH_DISTINCT;
    parent_a = pt_parent_info(left, slash_a, &a);
    parent_b = pt_parent_info(right, slash_b, &b);
    if (parent_a < 0 || parent_b < 0) return PT_PATH_UNCHECKED;
    return parent_a && parent_b && a.st_dev == b.st_dev && a.st_ino == b.st_ino
           ? PT_PATH_SAME : PT_PATH_DISTINCT;
}
#else
static pt_path_relation pt_compare_paths(const char *left, const char *right) {
    return strcmp(left, right) == 0 ? PT_PATH_SAME : PT_PATH_DISTINCT;
}
#endif
#endif
#endif
