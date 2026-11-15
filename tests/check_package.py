"""Install the package and consume it from independent C and C++ projects."""
import json
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

cmake, build, source = sys.argv[1:]
source = pathlib.Path(source)


def execute(*command):
    subprocess.run(command, check=True)


with tempfile.TemporaryDirectory(prefix='platest package ') as directory:
    root = pathlib.Path(directory)
    prefix = root / 'prefix'
    execute(cmake, '--install', build, '--prefix', str(prefix))
    for language, extension in (('C', 'c'), ('CXX', 'cpp')):
        project = root / language
        project.mkdir()
        example = (source / 'examples' / f'basic.{extension}').read_text()
        if language == 'C':
            example += '\nPT_TEST(discovery, skip) { PT_SKIP("intentional skip"); }\n'
        (project / f'test.{extension}').write_text(example)
        (project / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.16)
project(consumer LANGUAGES {language})
find_package(platest 0.3 REQUIRED CONFIG)
add_executable(consumer test.{extension})
target_link_libraries(consumer PRIVATE platest::main)
enable_testing()
platest_discover_tests(consumer TEST_PREFIX consumer.
    XML_OUTPUT_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/xml" PROPERTIES TIMEOUT 10)
''')
        execute(cmake, '-S', str(project), '-B', str(project / 'build'),
                f'-DCMAKE_PREFIX_PATH={prefix}', '-DCMAKE_BUILD_TYPE=Release')
        execute(cmake, '--build', str(project / 'build'))
        executable = project / 'build' / ('consumer.exe' if sys.platform == 'win32' else 'consumer')
        execute(str(executable))
        ctest = str(pathlib.Path(cmake).parent / ('ctest.exe' if sys.platform == 'win32' else 'ctest'))
        listing = subprocess.run([ctest, '--test-dir', str(project / 'build'), '--show-only=json-v1'],
                                 capture_output=True, text=True, check=True)
        tests = json.loads(listing.stdout)['tests']
        assert len(tests) == (3 if language == 'C' else 1), tests
        assert all(test['name'].startswith('consumer.') for test in tests)
        assert all(next(prop['value'] for prop in test['properties'] if prop['name'] == 'TIMEOUT') == 10
                   for test in tests)
        result = subprocess.run([ctest, '--test-dir', str(project / 'build'), '--parallel', '1', '--output-on-failure'],
                                capture_output=True, text=True, check=True)
        print(result.stdout)
        if language == 'C':
            assert 'Skipped' in result.stdout
        assert len(list((project / 'build/xml').glob('*.xml'))) == len(tests)
        if language == 'C':
            skip_test = next(test for test in tests if test['name'] == 'consumer.discovery.skip')
            properties = {prop['name']: prop['value'] for prop in skip_test['properties']}
            assert properties['SKIP_RETURN_CODE'] == 77
            assert 'SKIP_REGULAR_EXPRESSION' not in properties
            skip_report = project / 'build/xml/discovery.skip.xml'
            skip_report.unlink()
            # An existing directory cannot be opened as a report file, including
            # when tests run with privileges that bypass ordinary permission bits.
            skip_report.mkdir()
            direct = subprocess.run([str(executable), '--pt_filter=discovery.skip', '--pt_ctest',
                                     f'--pt_junit={skip_report}'], capture_output=True, text=True)
            assert direct.returncode == 2, direct
            regression = subprocess.run([ctest, '--test-dir', str(project / 'build'), '--parallel', '1',
                                         '-R', '^consumer.discovery.skip$', '--output-on-failure',
                                         '--output-junit', str(project / 'regression.xml')],
                                        capture_output=True, text=True)
            assert regression.returncode != 0, regression.stdout + regression.stderr
            cases = ET.parse(project / 'regression.xml').getroot().findall('.//testcase')
            assert len(cases) == 1
            assert cases[0].find('failure') is not None
            assert cases[0].find('skipped') is None
            assert 'cannot write report' in regression.stdout + regression.stderr
            print('Skip followed by report I/O failure remains a CTest failure')
print('Installed package checks passed')
