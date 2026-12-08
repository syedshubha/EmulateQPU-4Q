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
        ('calibrate', 'Fit or recharacterize one coherent gate pulse'),
        ('calibrate-layer', 'Fit one simultaneous layer on its full dressed process'),
        ('compile', 'Compile logical gate JSON, QASM, or IQM Circuit JSON'),
    ):
        command = sub.add_parser(name, help=description)
        command.add_argument('--output', type=Path, required=True, help='Fresh output JSON file')
        if name in ('demo', 'calibrate'):
            command.add_argument('--gate', choices=['x', 'sx', 'cz', 'ecr'], default='cz')
            command.add_argument('--qubits', nargs='+', help='Data labels; defaults to q0 or q0 q1')
        if name in ('template', 'calibrate'):
            source = command.add_mutually_exclusive_group()
            source.add_argument('--cell', type=Path, help='Explicit chain cell JSON, including extracted cells')
            if name == 'template':
                source.add_argument('--eagle-ecr', action='store_true', help='Use an assumed directly coupled fixed-frequency pair')
                source.add_argument('--low-zz', action='store_true', help='Select the reduced idle-ZZ reference circuit')
                source.add_argument('--low-zz-cz', action='store_true', help='Select the quiet q0–q1 CZ template with an assumed charging matrix')
                source.add_argument('--from-request', type=Path, help='Promote an existing chain request to a gate template')
            else:
                source.add_argument('--template', type=Path, help='Experiment with a complete dressed encoding')
            command.add_argument('--dimensions', nargs='+', type=int, help='Retained dimensions when using --cell')
            command.add_argument('--excitation-cap', type=int, help='Optional excitation cap for the supplied circuit')
        if name == 'calibrations':
            bundle = command.add_mutually_exclusive_group()
            bundle.add_argument('--eagle-ecr', action='store_true', help='Export calibrations for the fixed-frequency ECR pair')
            bundle.add_argument('--low-zz-cz', action='store_true', help='Export the quiet q0–q1 CZ calibration for an assumed charging matrix')
            command.add_argument('--excitation-cap', type=int, help='Quiet CZ basis when using --low-zz-cz')
        elif name == 'calibrate':
            command.add_argument('--lobe-ns', type=float, help='ECR duration of each cross-resonance lobe')
            command.add_argument('--echo-ns', type=float, help='ECR duration of the echo pulse')
            command.add_argument('--max-evaluations', type=int, help='ECR fit evaluation budget')
            command.add_argument('--refit', action='store_true', help='Fit a new pulse starting from the bundled parameters')
            command.add_argument('--duration-ns', type=float, help='Pulse duration or seed with --fit-duration')
            command.add_argument('--amplitude', type=float, help='Amplitude seed in GHz, µV, Φ0, or mA for the selected control')
            command.add_argument('--drive-line', help='Physical voltage line for X and SX')
            control = command.add_mutually_exclusive_group()
            control.add_argument('--flux-line', help='Physical current line for CZ')
            control.add_argument('--coupler', help='Direct SQUID flux control for CZ')
            command.add_argument('--fit-duration', action='store_true', help='Tune CZ duration at fixed amplitude')
        elif name == 'calibrate-layer':
            command.add_argument('layer', type=Path, help='JSON object containing simultaneous gate instructions')
            command.add_argument('--template', type=Path)
            command.add_argument('--calibrations', type=Path)
            command.add_argument('--max-evaluations', type=int, default=40)
            command.add_argument('--scale-range', nargs=2, type=float, default=(.8, 1.2), metavar=('LOW', 'HIGH'))
        elif name == 'compile':
            command.add_argument('circuit', type=Path)
            command.add_argument('--format', choices=['qasm', 'gates', 'iqm', 'tenants'], default='qasm')
            command.add_argument('--template', type=Path)
            command.add_argument('--calibrations', type=Path)
            command.add_argument('--initial-bits', help='One selected dressed input instead of the full coherent process')
            command.add_argument('--shots', type=int, help='Sample this many physical histories from the selected input')
            command.add_argument('--iqm-qubit', action='append', default=[], metavar='IQM_LABEL=DATA_LABEL')


def run_command(args):
    from .gate_demo import gate_demo_request, low_zz_cz_request, low_zz_demo_request
    from .gate_inputs import parse_iqm, parse_qasm
    from .gates import compile_gates, demo_calibrations

    if args.output.exists() or args.output.is_symlink():
        raise ValueError('Gate output already exists')
    template = None
    if args.gates_command in ('template', 'calibrate'):
        if args.cell is not None:
            from .gate_calibration import gate_template_from_cell

            template = gate_template_from_cell(read_json(args.cell), dimensions=args.dimensions,
                                                excitation_cap=args.excitation_cap)
        elif args.gates_command == 'template' and args.from_request is not None:
            if args.dimensions is not None:
                raise ValueError('--from-request preserves the supplied retained dimensions')
            from .gate_calibration import gate_template_from_request

            template = gate_template_from_request(read_json(args.from_request), excitation_cap=args.excitation_cap)
        elif args.gates_command == 'template' and args.low_zz_cz:
            if args.dimensions is not None:
                raise ValueError('The quiet CZ template fixes the local dimensions')
            cap = 6 if args.excitation_cap is None else args.excitation_cap
            template = low_zz_cz_request(excitation_cap=cap)
        elif args.dimensions is not None or args.excitation_cap is not None:
            raise ValueError('Basis overrides require --cell or --from-request')
    if args.gates_command == 'template':
        if args.eagle_ecr:
            from .ecr import ecr_template
            value = ecr_template()
        else:
            value = low_zz_demo_request() if args.low_zz else (template or gate_demo_request())
    elif args.gates_command == 'calibrations':
        if args.eagle_ecr:
            from .ecr import ecr_calibrations
            if args.excitation_cap is not None:
                raise ValueError('The bundled ECR library fixes its retained basis')
            value = ecr_calibrations()
        else:
            value = demo_calibrations(low_zz_cz=args.low_zz_cz, excitation_cap=args.excitation_cap)
    elif args.gates_command == 'calibrate-layer':
        from .gate_calibration import calibrate_layer
        layer = read_json(args.layer)
        if not isinstance(layer, dict) or set(layer) != {'instructions'}:
            raise ValueError('Expected an object with a simultaneous instructions list')
        value = calibrate_layer(read_json(args.template) if args.template else gate_demo_request(),
                                read_json(args.calibrations) if args.calibrations else demo_calibrations(),
                                layer['instructions'], max_evaluations=args.max_evaluations, scale_range=args.scale_range)
    elif args.gates_command in ('demo', 'calibrate'):
        count = 2 if args.gate in ('cz', 'ecr') else 1
        if args.gates_command == 'calibrate':
            from .gate_calibration import calibrate_gate

            if args.template is not None:
                template = read_json(args.template)
            if args.gate == 'ecr' and template is None:
                from .ecr import ecr_template
                template = ecr_template()
            cell = (template or gate_demo_request())['device']['cell']
            labels = [label for label, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data']
            value = calibrate_gate(args.gate, args.qubits or labels[:count], template=template, refit=args.refit,
                                   duration=args.duration_ns, amplitude=args.amplitude, drive_line=args.drive_line,
                                   flux_line=args.flux_line, coupler=args.coupler, fit_duration=args.fit_duration,
                                   lobe_ns=args.lobe_ns, echo_ns=args.echo_ns, max_evaluations=args.max_evaluations)
        else:
            qubits = args.qubits or ['q0', 'q1'][:count]
            if args.gate == 'ecr':
                from .ecr import ecr_template, ecr_calibrations
                template, library = ecr_template(), ecr_calibrations()
            else:
                template, library = gate_demo_request(), demo_calibrations()
            value = compile_gates(template, library, [{'gate': args.gate, 'qubits': qubits}])
    else:
        library = read_json(args.calibrations) if args.calibrations else demo_calibrations()
        template = read_json(args.template) if args.template else gate_demo_request()
        cell = template['device']['cell']
        labels = [q for q, r in zip(cell['mode_labels'], cell['mode_roles']) if r == 'data']
        if args.shots is not None:
            template['shots'] = args.shots
            template['initial']['labels'] = [args.initial_bits or '0'*len(labels)]
            template['metrics'] = None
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
        elif args.format == 'tenants':
            from .tenants import compile_tenants
            if args.template is None:
                # Overlapping drives on the demo can exceed its single-gate Gram error budget.
                template['solver'].update(rtol=1e-9, atol=1e-11)
            value = compile_tenants(template, library, read_json(args.circuit)['tenants'], initial_bits=args.initial_bits)
        else:
            instructions = read_json(args.circuit)['instructions']
        if args.format != 'tenants':
            value = compile_gates(template, library, instructions, initial_bits=args.initial_bits)
    atomic_json(args.output, value)
    return {'status': 'PASS', 'output': str(args.output),
            'operations': len(value['program']['operations']) if 'program' in value else None}
