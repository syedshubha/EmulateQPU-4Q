"""Local circuit interchange for the calibrated gate compiler."""
from __future__ import annotations

import ast
import math
import operator
import re

from ._engine.model import _real
from ._engine.program import MAX_PROGRAM_OPERATIONS
from .gates import LOGICAL_ARITY

_IDENTIFIER = r'[A-Za-z_][A-Za-z_0-9]*'
_REFERENCE = rf'({_IDENTIFIER})(?:\s*\[\s*(\d{{1,3}})\s*\])?'
_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _angle(expression):
    if len(expression) > 120:
        raise ValueError('Rotation expression is too long')

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == 'pi':
            return math.pi
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            return evaluate(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return _ARITHMETIC[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError('Rotation requires arithmetic on numeric constants and pi')

    try:
        value = evaluate(ast.parse(expression.strip(), mode='eval').body)
    except (SyntaxError, ArithmeticError) as exc:
        raise ValueError('Invalid rotation expression: ' + expression) from exc
    return _real(value, 'rotation angle')


def _reference(token, registers):
    match = re.fullmatch(_REFERENCE, token.strip())
    if match is None or match[1] not in registers:
        raise ValueError('Undeclared or unsupported register reference: ' + token)
    values = registers[match[1]]
    if match[2] is None:
        return values
    i = int(match[2])
    if i >= len(values):
        raise ValueError('Register index is out of range: ' + token)
    return [values[i]]


def _broadcast(gate, operands):
    size = max(map(len, operands))
    if any(len(group) not in (1, size) for group in operands):
        raise ValueError('Broadcast register widths disagree for ' + gate)
    return zip(*(group * size if len(group) == 1 else group for group in operands))


def _native_ecr_declaration(source):
    """Consume the ECR definition emitted by Qiskit QASM 2 and 3 exporters."""
    pattern = rf'(?<=;)\s*gate\s+ecr\s+({_IDENTIFIER})\s*,\s*({_IDENTIFIER})\s*\{{([^{{}}]*)\}}'

    def recognize(match):
        control, target, body = match.groups()
        expected = (rf'\s*s\s+{control}\s*;\s*sx\s+{target}\s*;'
                    rf'\s*cx\s+{control}\s*,\s*{target}\s*;\s*x\s+{control}\s*;\s*')
        if control == target or not re.fullmatch(expected, body):
            raise ValueError('Custom ECR definition differs from the supported native gate')
        return ' '

    source, count = re.subn(pattern, recognize, source)
    if count > 1:
        raise ValueError('Duplicate ECR gate definition')
    return source


def parse_qasm(source, data_labels):
    """Read a straight-line subset of OpenQASM 2.0 and 3.0 without external includes."""
    if not isinstance(source, str) or len(source.encode()) > 100_000:
        raise ValueError('OpenQASM input must be text of at most 100,000 bytes')
    source = re.sub(r'/\*.*?\*/|//[^\n]*', ' ', source, flags=re.S).strip()
    source = _native_ecr_declaration(source)
    if not source.endswith(';'):
        raise ValueError('OpenQASM statements require semicolons')
    header, *statements = [statement.strip() for statement in source[:-1].split(';')]
    version = re.fullmatch(r'OPENQASM\s+([23])(?:\.0)?', header)
    if version is None:
        raise ValueError('Expected OPENQASM 2.0 or 3.0 header')
    major = int(version[1])
    qregs, cregs, operations = {}, {}, []
    nq = nc = 0
    for statement in statements:
        if not statement:
            raise ValueError('Empty OpenQASM statement')
        standard_include = 'qelib1.inc' if major == 2 else 'stdgates.inc'
        if re.fullmatch(r'include\s+"' + re.escape(standard_include) + '"', statement):
            continue
        if major == 2:
            declaration = re.fullmatch(rf'(qreg|creg)\s+({_IDENTIFIER})\s*\[\s*(\d{{1,3}})\s*\]', statement)
            kind, name, width = declaration.groups() if declaration else (None, None, None)
        else:
            declaration = re.fullmatch(rf'(qubit|bit)(?:\s*\[\s*(\d{{1,3}})\s*\])?\s+({_IDENTIFIER})', statement)
            kind, width, name = declaration.groups() if declaration else (None, None, None)
        if declaration:
            width = int(width or 1)
            if name in qregs or name in cregs or width < 1:
                raise ValueError('Registers need unique names and positive widths')
            if kind in ('qreg', 'qubit'):
                if nq + width > len(data_labels):
                    raise ValueError('Circuit declares more qubits than the device provides')
                qregs[name] = data_labels[nq:nq + width]
                nq += width
            else:
                nc += width
                if nc > 64:
                    raise ValueError('Circuit declares more than 64 classical bits')
                cregs[name] = [f'{name}[{i}]' for i in range(width)]
            continue
        if major == 2:
            measurement = re.fullmatch(r'measure\s+(.+?)\s*->\s*(.+)', statement)
            source_bit, target_bit = measurement.groups() if measurement else (None, None)
        else:
            measurement = re.fullmatch(r'(.+?)\s*=\s*measure\s+(.+)', statement)
            target_bit, source_bit = measurement.groups() if measurement else (None, None)
        if measurement:
            qubits, bits = _reference(source_bit, qregs), _reference(target_bit, cregs)
            if len(qubits) != len(bits):
                raise ValueError('Measurement source and destination widths disagree')
            operations += [{'gate': 'measure', 'qubits': [q], 'destination': b} for q, b in zip(qubits, bits)]
        elif major == 3 and (delay := re.fullmatch(r'delay\s*\[\s*([0-9.eE+\-]+)\s*(ps|ns|us|ms|s)\s*\](?:\s+(.+))?', statement)):
            duration = _real(float(delay[1]), 'delay', 0.) * {'ps': .001, 'ns': 1., 'us': 1e3, 'ms': 1e6, 's': 1e9}[delay[2]]
            all_qubits = [q for register in qregs.values() for q in register]
            if delay[3] is not None:
                qubits = [q for token in delay[3].split(',') for q in _reference(token, qregs)]
                if sorted(qubits) != sorted(all_qubits):
                    raise ValueError('Timed delays require all declared qubits')
            operations.append({'gate': 'delay', 'qubits': all_qubits, 'duration_ns': duration})
        else:
            instruction = re.fullmatch(rf'({_IDENTIFIER})(?:\s*\((.*)\))?\s+(.+)', statement, re.S)
            if instruction is None or instruction[1] not in (set(LOGICAL_ARITY) | {'barrier'}):
                raise ValueError('Unsupported OpenQASM statement: ' + statement[:120])
            gate, parameter, targets = instruction.groups()
            groups = [_reference(token, qregs) for token in targets.split(',')]
            expects_angle = gate in ('rx', 'ry', 'rz')
            if expects_angle != (parameter is not None):
                raise ValueError('Wrong parameter count for ' + gate)
            if gate == 'barrier':
                operations.append({'gate': gate, 'qubits': list(dict.fromkeys(q for group in groups for q in group))})
            else:
                if len(groups) != LOGICAL_ARITY[gate]:
                    raise ValueError('Wrong operand count for ' + gate)
                extra = {'angle_rad': _angle(parameter)} if expects_angle else {}
                operations += [{'gate': gate, 'qubits': list(qubits), **extra} for qubits in _broadcast(gate, groups)]
        if len(operations) > MAX_PROGRAM_OPERATIONS:
            raise ValueError(f'OpenQASM expands beyond {MAX_PROGRAM_OPERATIONS} instructions')
    if not qregs:
        raise ValueError('OpenQASM circuit must declare a quantum register')
    return operations


def parse_iqm(circuit, data_labels, *, mapping=None):
    """Read IQM Circuit JSON with native PRX, CZ and measurements."""
    if not isinstance(circuit, dict) or not isinstance(circuit.get('instructions'), list):
        raise ValueError('IQM Circuit must contain an instructions list')
    aliases = {q: q for q in data_labels}
    aliases.update(mapping or {})
    if any(q not in data_labels for q in aliases.values()):
        raise ValueError('IQM qubit mapping points outside the device')
    operations = []
    for instruction in circuit['instructions']:
        if not isinstance(instruction, dict):
            raise ValueError('IQM instruction must be an object')
        name = instruction.get('name')
        locus_key = 'locus' if 'locus' in instruction else 'qubits'
        locus = instruction.get(locus_key)
        args = instruction.get('args', {})
        if set(instruction) - {'name', locus_key, 'args', 'implementation'} or instruction.get('implementation') is not None:
            raise ValueError('IQM hardware-specific operation overrides are unsupported')
        if (not isinstance(locus, list) or not locus or not isinstance(args, dict)
                or any(not isinstance(q, str) or q not in aliases for q in locus)):
            raise ValueError('IQM qubit is missing from the declared mapping')
        qubits = [aliases[q] for q in locus]
        if name == 'prx' and len(qubits) == 1:
            if set(args) == {'angle', 'phase'}:
                angle, phase = [_real(args[k], 'IQM ' + k) for k in ('angle', 'phase')]
            elif set(args) == {'angle_t', 'phase_t'}:
                angle, phase = [2 * math.pi * _real(args[k], 'IQM ' + k) for k in ('angle_t', 'phase_t')]
            else:
                raise ValueError('IQM PRX expects angle and phase in radians or legacy turns')
            rotation = {'gate': 'rx', 'qubits': qubits, 'angle_rad': angle}
            if abs(angle - math.pi) < 1e-12:
                rotation = {'gate': 'x', 'qubits': qubits}
            elif abs(angle - math.pi / 2) < 1e-12:
                rotation = {'gate': 'sx', 'qubits': qubits}
            if phase:
                operations.append({'gate': 'rz', 'qubits': qubits, 'angle_rad': -phase})
            operations.append(rotation)
            if phase:
                operations.append({'gate': 'rz', 'qubits': qubits, 'angle_rad': phase})
        elif name in ('cz', 'barrier') and not args:
            operations.append({'gate': name, 'qubits': qubits})
        elif name == 'measure' and set(args) == {'key'} and isinstance(args['key'], str) and args['key']:
            operations += [
                {'gate': 'measure', 'qubits': [q], 'destination': args['key'] if len(qubits) == 1 else f'{args["key"]}[{i}]'}
                for i, q in enumerate(qubits)
            ]
        else:
            raise ValueError('Unsupported IQM instruction: ' + str(name))
        if len(operations) > MAX_PROGRAM_OPERATIONS:
            raise ValueError(f'IQM circuit expands beyond {MAX_PROGRAM_OPERATIONS} instructions')
    return operations
