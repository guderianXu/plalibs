"""Integration tests for observable behavior, including deliberate failures."""
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

c_binary, cpp_binary, probes = map(str, map(pathlib.Path, sys.argv[1:]))


def run(binary, *args, code=0):
    result = subprocess.run([binary, *args], capture_output=True, text=True)
    assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
    return result.stdout


with tempfile.TemporaryDirectory() as directory:
    report = pathlib.Path(directory) / 'results.xml'
    for binary, count in ((c_binary, 7), (cpp_binary, 8)):
        run(binary, f'--pt_junit={report}')
        suite = ET.parse(report).getroot().find('testsuite')
        assert int(suite.attrib['tests']) == count
        assert suite.attrib['failures'] == '0'
        assert len(suite.findall('testcase')) == count

    output = run(c_binary, '--pt_filter=c.str?ngs', '--pt_list_tests')
    assert output.strip() == 'c.strings'
    assert run(c_binary, '--pt_filter=fixture.*', '--pt_list_tests').splitlines() == [
        'fixture.a_use', 'fixture.b_cleanup']
    run(c_binary, '--pt_filter=absent.*', code=2)
    run(c_binary, '--unknown', code=2)
    run(c_binary, '--pt_junit=', code=2)
    run(c_binary, '--help')
    run(c_binary, f'--pt_junit={directory}/missing/output.xml', code=2)

    output = run(probes, '--pt_filter=expect.*', code=1)
    assert 'CONTINUED' in output
    assert output.count('failure:') == 2
    output = run(probes, '--pt_filter=fatal.*', code=1)
    assert 'DESTROYED' in output and 'UNREACHABLE' not in output
    for fixture in ('BadSetup', 'ThrowSetup'):
        output = run(probes, f'--pt_filter={fixture}.*', code=1)
        assert 'TEARDOWN' in output and 'UNREACHABLE' not in output
    assert 'FIXTURE_DESTROYED' in run(probes, '--pt_filter=BadSetup.*', code=1)
    for name in ('exception.standard', 'exception.unknown', 'print.unprintable',
                 'integer.signed_unsigned', 'near.nan', 'near.invalid_tolerance', 'near.infinite_tolerance'):
        run(probes, f'--pt_filter={name}', code=1)

    run(probes, '--pt_filter=skip.*', f'--pt_junit={report}')
    suite = ET.parse(report).getroot().find('testsuite')
    assert suite.attrib['skipped'] == '1'
    assert suite.find('testcase/skipped').attrib['message'] == 'later <&"\'>'

    run(probes, '--pt_filter=skip.*', '--pt_ctest', code=77)
    run(probes, '--pt_filter=skip.*', '--pt_ctest', f'--pt_junit={report}', code=77)
    run(probes, '--pt_filter=skip.*', '--pt_ctest',
        f'--pt_junit={directory}/missing/output.xml', code=2)
    run(probes, '--pt_filter=expect.*', '--pt_ctest', code=1)
    run(probes, '--pt_filter=absent.*', '--pt_ctest', code=2)
    run(probes, '--pt_filter=skip.*', '--pt_ctest', '--pt_list_tests')
    run(c_binary, '--pt_filter=c.strings', '--pt_ctest')

    run(probes, '--pt_filter=escape.*', f'--pt_junit={report}', code=1)
    failure = ET.parse(report).getroot().find('testsuite/testcase/failure')
    assert 'bad <&"\'>?' in failure.text

    for name in ('throws.missing', 'throws.wrong_standard', 'throws.wrong_unknown',
                 'throws.no_throw_standard', 'throws.no_throw_unknown'):
        output = run(probes, f'--pt_filter={name}', code=1)
        assert 'probes.cpp:' in output and 'Expected ' in output
    assert 'CONTINUED' in run(probes, '--pt_filter=throws.missing', code=1)
    for name in ('throws.fatal', 'throws.fatal_no_throw', 'throws.preserves_fatal',
                 'throws.preserves_fatal_no_throw', 'throws.check_failure'):
        output = run(probes, f'--pt_filter={name}', code=1)
        assert 'UNREACHABLE' not in output
        assert output.count('failure:') == 1
    assert 'DESTROYED' in run(probes, '--pt_filter=throws.fatal', code=1)
    output = run(probes, '--pt_filter=throws.preserves_skip')
    assert 'UNREACHABLE' not in output and '1 skipped' in output
    for name in ('throws.callback_expect_fatal', 'throws.body_expect_fatal'):
        output = run(probes, f'--pt_filter={name}', code=1)
        assert 'UNREACHABLE' not in output and output.count('failure:') == 1
    for name in ('throws.callback_expect_continues', 'throws.prior_failure'):
        output = run(probes, f'--pt_filter={name}', code=1)
        assert 'CONTINUED' in output and output.count('failure:') == 1
    for name in ('compare.ne', 'compare.lt', 'compare.le', 'compare.gt', 'compare.ge', 'compare.fatal'):
        output = run(probes, f'--pt_filter={name}', code=1)
        assert 'left:' in output and 'right:' in output
        assert 'UNREACHABLE' not in output
    for name, phase in (('exception.standard', 'test body'), ('exception.unknown', 'test body'),
                        ('ThrowSetup.suppressed', 'SetUp'), ('ThrowConstructor.suppressed', 'fixture construction'),
                        ('ThrowTeardown.recorded', 'TearDown')):
        output = run(probes, f'--pt_filter={name}', code=1)
        assert 'probes.cpp:' in output and '<exception>:0' not in output
        assert f'during {phase} (reported at test definition)' in output
    run(probes, '--pt_filter=trace.nested', f'--pt_junit={report}', code=1)
    failures = ET.parse(report).getroot().findall('testsuite/testcase/failure')
    assert len(failures) == 2
    assert 'pixel x=1, y=2' in failures[0].text and 'layout <&> width=3' in failures[0].text
    assert 'pixel x=' not in failures[1].text and 'layout <&> width=3' in failures[1].text
    assert 'STALE_CONTEXT' not in run(probes, '--pt_filter=trace.after_unwind', code=1)
    assert 'fatal context' in run(probes, '--pt_filter=trace.fatal', code=1)
    run(probes, '--pt_filter=trace.*', code=1)
    output = run(probes, '--pt_filter=print.enum_value', code=1)
    assert 'expected: 200' in output and 'actual: 201' in output
    output = run(probes, '--pt_filter=print.byte_values', code=1)
    assert 'expected: 0' in output and 'actual: 255' in output

    run(probes, f'--pt_junit={report}', code=1)
    suite = ET.parse(report).getroot().find('testsuite')
    cases = suite.findall('testcase')
    assert len(cases) == int(suite.attrib['tests'])
    assert sum(bool(case.findall('failure')) for case in cases) == int(suite.attrib['failures'])
    assert sum(bool(case.findall('skipped')) for case in cases) == int(suite.attrib['skipped'])
print('Behavior checks passed')
