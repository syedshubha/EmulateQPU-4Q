"""CLI for gate-calibration templates and offline circuit compilation."""
from __future__ import annotations

from pathlib import Path

from .io import atomic_json, read_json


def add_parser(commands):
    parser = commands.add_parser('gates', help='Compile gates to bound pulse experiments')
    sub = parser.add_subparsers(dest='gates_command', required=True)
    for name, description in (
        ('template', 'Write the assumed four-qubit gate model'),
        ('calibrations', 'Write the bundled coherent pulse calibrations'),
        ('demo', 'Compile one bundled gate for process-level replay'),
        ('calibrate', 'Fit and characterize one pulse on the four-qubit gate demo'),
        ('compile', 'Compile logical gate JSON, QASM, or IQM Circuit JSON'),
    ):
        command = sub.add_parser(name, help=description)
        command.add_argument('--output', type=Path, required=True, help='Fresh output JSON file')
        if name in ('demo', 'calibrate'):
            command.add_argument('--gate', choices=['x', 'sx', 'cz'], default='cz')
            command.add_argument('--qubits', nargs='+', help='Data labels; defaults to q0 or q0 q1')
        elif name == 'compile':
            command.add_argument('circuit', type=Path)
            command.add_argument('--format', choices=['qasm', 'gates', 'iqm'], default='qasm')
            command.add_argument('--template', type=Path)
            command.add_argument('--calibrations', type=Path)
            command.add_argument('--initial-bits', help='One selected dressed input instead of the full coherent process')
            command.add_argument('--iqm-qubit', action='append', default=[], metavar='IQM_LABEL=DATA_LABEL')


def run_command(args):
    from .gate_demo import gate_demo_request
    from .gate_inputs import parse_iqm, parse_qasm
    from .gates import compile_gates, demo_calibrations

    if args.output.exists() or args.output.is_symlink():
        raise ValueError('Gate output already exists')
    if args.gates_command == 'template':
        value = gate_demo_request()
    elif args.gates_command == 'calibrations':
        value = demo_calibrations()
    elif args.gates_command in ('demo', 'calibrate'):
        qubits = args.qubits or (['q0', 'q1'] if args.gate == 'cz' else ['q0'])
        if args.gates_command == 'calibrate':
            from .gate_calibration import calibrate_demo_gate

            value = calibrate_demo_gate(args.gate, qubits)
        else:
            value = compile_gates(gate_demo_request(), demo_calibrations(), [{'gate': args.gate, 'qubits': qubits}])
    else:
        library = read_json(args.calibrations) if args.calibrations else demo_calibrations()
        template = read_json(args.template) if args.template else gate_demo_request()
        cell = template['device']['cell']
        labels = [q for q, r in zip(cell['mode_labels'], cell['mode_roles']) if r == 'data']
        if args.iqm_qubit and args.format != 'iqm':
            raise ValueError('--iqm-qubit requires --format iqm')
        if args.format == 'qasm':
            with args.circuit.open(encoding='utf-8') as source:
                instructions = parse_qasm(source.read(100_001), labels)
        elif args.format == 'iqm':
            mapping = {}
            for item in args.iqm_qubit:
                external, separator, data = item.partition('=')
                if not separator or not external or not data or external in mapping:
                    raise ValueError('--iqm-qubit requires unique IQM_LABEL=DATA_LABEL pairs')
                mapping[external] = data
            instructions = parse_iqm(read_json(args.circuit), labels, mapping=mapping)
        else:
            instructions = read_json(args.circuit)['instructions']
        value = compile_gates(template, library, instructions, initial_bits=args.initial_bits)
    atomic_json(args.output, value)
    return {'status': 'PASS', 'output': str(args.output),
            'operations': len(value['program']['operations']) if 'program' in value else None}
