# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Static checks that importing package code cannot touch files.

These tests read source files with ``ast``; they never import or run the modules they check.
"""

import ast
from pathlib import Path

import toml

PYTHON_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = PYTHON_ROOT / 'gelgenie'

# Calls that create, move, delete or overwrite files (or run processes) if made at import time.
FILE_CHANGING_CALLS = {
    'remove', 'unlink', 'rename', 'replace', 'rmtree', 'move', 'copy', 'copy2', 'copyfile', 'copytree',
    'makedirs', 'mkdir', 'rmdir', 'create_dir_if_empty', 'imwrite', 'imsave', 'savefig', 'save', 'to_csv',
    'dump', 'write', 'write_text', 'write_bytes', 'save_bioimageio_package', 'system', 'run', 'Popen',
}


def _is_main_guard(node):
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__')


def _call_name(call):
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _opens_for_writing(call):
    if _call_name(call) != 'open':
        return False
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == 'mode'), None)
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and any(c in mode.value for c in 'wax+')


def import_time_file_changes(path):
    """Returns 'line: call()' strings for file-changing calls that would run when the module is imported."""
    tree = ast.parse(path.read_text(), filename=str(path))
    hits = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or _is_main_guard(node):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and (_call_name(sub) in FILE_CHANGING_CALLS or _opens_for_writing(sub)):
                hits.append(f'{sub.lineno}: {_call_name(sub)}()')
    return hits


def test_checker_detects_file_changes(tmp_path):
    sample = tmp_path / 'sample.py'
    sample.write_text('import shutil\nshutil.move("a", "b")\n\ndef f():\n    shutil.move("c", "d")\n\n'
                      'with open("x.txt", "w") as fh:\n    fh.write("1")\n\n'
                      'if __name__ == "__main__":\n    shutil.rmtree("z")\n')
    assert import_time_file_changes(sample) == ['2: move()', '7: open()', '8: write()']


def test_no_package_module_changes_files_on_import():
    unsafe = {}
    for path in sorted(PACKAGE_ROOT.rglob('*.py')):
        relative = path.relative_to(PACKAGE_ROOT)
        if relative.parts[0] == 'legacy':
            continue
        hits = import_time_file_changes(path)
        if hits:
            unsafe[relative.as_posix()] = hits
    assert not unsafe, f'Modules that change files when imported (move that code into a main() function): {unsafe}'


def test_legacy_code_is_not_installed():
    config = toml.load(PYTHON_ROOT / 'pyproject.toml')
    assert 'gelgenie.legacy*' in config['tool']['setuptools']['packages']['find']['exclude']
    assert not list((PACKAGE_ROOT / 'legacy').rglob('__init__.py'))


def test_console_scripts_point_at_existing_functions():
    config = toml.load(PYTHON_ROOT / 'pyproject.toml')
    for command, target in config['project']['scripts'].items():
        module, function = target.split(':')
        relative = Path(*module.split('.')[1:])
        candidates = [PACKAGE_ROOT / relative.with_suffix('.py'), PACKAGE_ROOT / relative / '__init__.py']
        source = next((c for c in candidates if c.exists()), None)
        assert source is not None, f'{command}: module {module} not found'
        functions = {n.name for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)}
        assert function in functions, f'{command}: {function} not defined in {source}'
