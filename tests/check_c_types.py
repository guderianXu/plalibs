"""Verify opt-in C11 integer categories without running ill-typed assertions."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--include', type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    prefix = '#define PT_STRICT_C_INTEGERS 1\n#include <platest/platest.h>\n'
    with tempfile.TemporaryDirectory(prefix='platest-c-types-') as directory:
        path = Path(directory) / 'check.c'

        def check(body, accepted, standard='c11', strict=True):
            path.write_text((prefix if strict else '#include <platest/platest.h>\n')
                            + 'void check(void) { ' + body + ' }\n')
            result = subprocess.run([args.cc, f'-std={standard}', '-Werror', '-I', str(args.include),
                                     '-fsyntax-only', str(path)], capture_output=True, text=True)
            assert (result.returncode == 0) == accepted, (body, result.stderr)
            if not accepted:
                assert result.stderr, body

        check('PT_EXPECT_EQ_INT(INTMAX_MIN, INTMAX_MAX);', True)
        check('PT_EXPECT_LT_UINT((uintmax_t)0, UINTMAX_MAX);', True)
        check('PT_EXPECT_EQ_INT((signed char)-1, (short)-1);', True)
        check('PT_EXPECT_EQ_UINT((_Bool)1, (unsigned char)1);', True)
        for body in ('PT_EXPECT_EQ_INT(UINTMAX_MAX, -1);',
                     'PT_EXPECT_EQ_UINT(-1, UINTMAX_MAX);',
                     'PT_EXPECT_LT_INT(1u, 2);',
                     'PT_EXPECT_GE_UINT(1, 0u);',
                     'PT_EXPECT_EQ_INT(1.5, 1);',
                     'PT_EXPECT_EQ_INT((void*)0, 0);'):
            check(body, False)
        check('PT_EXPECT_EQ_INT(1, 1);', False, standard='c99')
        check('PT_EXPECT_EQ_INT(1, 1);', True, standard='c99', strict=False)
    print('Strict C11 categories reject unsigned/signed misuse, floats and pointers; C99 remains available')


if __name__ == '__main__':
    main()
