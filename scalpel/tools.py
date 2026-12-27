"""Tool registry. The command line and the agent loop use the same dispatcher."""
from . import instruments as I
from .errors import ScalpelError
from .offline import OFFLINE_ERROR, is_offline
from .training import finetune

_PART = {'type': 'string', 'enum': ['diag', 'guard'], 'description': 'Data part. Default diag.'}
_INDEX = {'type': 'array', 'description': 'One entry for each dimension: int, list of ints, {"range":[a,b]} or null (all).',
          'items': {'anyOf': [{'type': 'integer'}, {'type': 'null'},
                              {'type': 'array', 'items': {'type': 'integer'}},
                              {'type': 'object', 'properties': {'range': {'type': 'array', 'items': {'type': 'integer'},
                                                                          'minItems': 2, 'maxItems': 2}},
                               'required': ['range']}]}}
_NUMBERS = {'type': 'array', 'items': {'type': 'number'}}
_SELECT = {'type': 'object', 'description': 'Rows to change. Empty = all rows.',
           'properties': {'ids': {'type': 'array', 'items': {'type': 'integer'}},
                          'count_max': {'type': 'number'}, 'count_min': {'type': 'number'}}}


def _spec(name, fn, desc, props=None, required=()):
    return {'name': name, 'fn': fn, 'description': desc,
            'input_schema': {'type': 'object', 'properties': props or {}, 'required': list(required)}}


def _edit_tensor(s, name, value, mode='set', index=None):
    return s.add_edit({'op': 'tensor', 'name': name, 'mode': mode, 'value': value, 'index': index})


def _edit_rows(s, name, mode='zero', select=None, value=None):
    e = {'op': 'rows', 'name': name, 'mode': mode, 'select': select or {}}
    if value is not None:
        e['value'] = value
    return s.add_edit(e)


def _edit_lowrank(s, name, rank=None, rho=None):
    e = {'op': 'lowrank', 'name': name}
    if rank is not None:
        e['rank'] = rank
    elif rho is not None:
        e['rho'] = rho
    else:
        raise ScalpelError('Give rank or rho.')
    return s.add_edit(e)


def _edit_vector(s, name, values, axis=0, mode='scale'):
    return s.add_edit({'op': 'vector', 'name': name, 'axis': axis, 'mode': mode, 'values': values})


def _edit_layers(s, edits):
    if any(e.get('op') == 'trained' for e in edits):
        raise ScalpelError('Only finetune can make an edit with trained weights.')
    return _add_all(s, edits)


def _finetune(s, lrs=None, epochs=None, name_filter=None):
    edits, info = finetune(s, lrs, epochs, name_filter)
    return {**info, **(_add_all(s, edits) if edits else {})}


def _add_all(s, edits):
    """All edits or none: a wrong edit removes the earlier ones of the same call."""
    start = len(s.state['pending'])
    n = 0
    try:
        for e in edits:
            n += s.add_edit(e)['n_elements_changed']
    except Exception:
        s.state['pending'] = s.state['pending'][:start]
        s._write_state()
        s.working()
        raise
    return {'pending_edits': len(s.state['pending']), 'parameters_edited': len({e['name'] for e in edits}),
            'n_elements_changed': n}


TOOLS = [
    _spec('overview', I.overview, 'Parameters (names, shapes, training counts), modules, classes, split sizes and metrics.',
          {'name_filter': {'type': 'string', 'description': 'List only parameters whose name contains this text.'},
           'max_parameters': {'type': 'integer'}}),
    _spec('metrics', I.get_metrics, 'Metrics of one part: original, committed and working weights.', {'part': _PART}),
    _spec('per_class', I.per_class, 'Recall and confusion row of each class, or recall and precision of each label.', {'part': _PART}),
    _spec('list_errors', I.list_errors, 'Wrong diag samples with margin and a preview. Regression and score tasks: the worst samples first.',
          {'true_class': {'type': 'integer'}, 'pred_class': {'type': 'integer'},
           'sort': {'type': 'string', 'enum': ['confident', 'borderline']},
           'limit': {'type': 'integer'}, 'offset': {'type': 'integer'}}),
    _spec('show_sample', I.show_sample, 'Label, model output (working and original) and description of one diag sample.',
          {'id': {'type': 'integer'}}, ['id']),
    _spec('weight_read', I.weight_read, 'Statistics of one parameter and the values of a slice.',
          {'name': {'type': 'string'}, 'index': _INDEX, 'max_values': {'type': 'integer'}}, ['name']),
    _spec('weight_stats', I.weight_stats, 'Short statistics of all parameters, with dead rows of 2-D tensors.',
          {'min_numel': {'type': 'integer'}, 'name_filter': {'type': 'string'}}),
    _spec('row_stats', I.row_stats, 'Row norms of a 2-D parameter, grouped by training count if the task gives counts.',
          {'name': {'type': 'string'}, 'buckets': _NUMBERS}, ['name']),
    _spec('activation_stats', I.activation_stats, 'Output statistics of one module on diag samples; dead units.',
          {'module': {'type': 'string'}, 'max_samples': {'type': 'integer'}}, ['module']),
    _spec('logit_shift_scan', I.logit_shift_scan, 'Diag metrics if a constant were added to one output (class, label or number). No change.',
          {'class_index': {'type': 'integer'}, 'shifts': _NUMBERS}),
    _spec('edit_tensor', _edit_tensor, 'EDIT. Write into a slice of a parameter. mode: set, add or scale. '
          'value: one number, or a nested list with the shape of the slice.',
          {'name': {'type': 'string'}, 'value': {'anyOf': [{'type': 'number'}, {'type': 'array'}]},
           'mode': {'type': 'string', 'enum': ['set', 'add', 'scale']}, 'index': _INDEX}, ['name', 'value']),
    _spec('edit_rows', _edit_rows,
          'EDIT. Change rows of a 2-D parameter. mode: zero, scale (value), mean (mean of the other trained rows), '
          'shrink (row x c/(c+value), c = training count). select: {"ids":[...]}, {"count_max":k}, {"count_min":k} or {} (all).',
          {'name': {'type': 'string'}, 'mode': {'type': 'string', 'enum': ['zero', 'scale', 'mean', 'shrink']},
           'select': _SELECT, 'value': {'type': 'number'}}, ['name']),
    _spec('edit_lowrank', _edit_lowrank, 'EDIT. Replace a 2-D parameter by its best rank-r copy (SVD). rank, or rho = share of the full rank.',
          {'name': {'type': 'string'}, 'rank': {'type': 'integer'}, 'rho': {'type': 'number'}}, ['name']),
    _spec('edit_vector', _edit_vector,
          'EDIT. Set, add or scale one value for each entry of one dimension of any parameter or buffer '
          '(for example one factor for each channel).',
          {'name': {'type': 'string'}, 'values': _NUMBERS, 'axis': {'type': 'integer'},
           'mode': {'type': 'string', 'enum': ['set', 'add', 'scale']}}, ['name', 'values']),
    _spec('edit_layers', _edit_layers,
          'EDIT. One coordinated edit over many layers: a list of edit objects (tensor, rows, lowrank, vector), '
          'applied in order. If one is wrong, none is kept.',
          {'edits': {'type': 'array', 'items': {'type': 'object'}}}, ['edits']),
    _spec('finetune', _finetune,
          'TRAINING, only in a session that allows it. Train the working model with gradients on diag, once for each '
          'learning rate. The best result on guard becomes pending edits, if it is better than before.',
          {'lrs': {**_NUMBERS, 'description': 'Learning rates to try. Default 1e-5, 1e-4, 1e-3.'},
           'epochs': {'type': 'integer', 'description': 'Default 5.'},
           'name_filter': {'type': 'string', 'description': 'Train only parameters whose name contains this text.'}}),
    _spec('evaluate', lambda s: s.evaluate(), 'Effect of the pending edits on diag and guard.'),
    _spec('commit', lambda s, rationale, error_type='': s.commit(rationale, error_type),
          'Accept the pending edits. Refused if the guard metric gets worse on diag or guard. Give your hypothesis.',
          {'rationale': {'type': 'string'}, 'error_type': {'type': 'string'}}, ['rationale']),
    _spec('rollback', lambda s: s.rollback(), 'Remove all pending edits.'),
    _spec('finalize', lambda s, note='': s.finalize(note),
          'End the session: test the committed weights once on the sealed holdout, save them, lock the session.',
          {'note': {'type': 'string'}}),
]
BY_NAME = {t['name']: t for t in TOOLS}


def dispatch(s, name, args=None, actor='operator', builtin_loop=False):
    """Call one tool. An offline session refuses a program with internet access; the built-in loop is accepted,
    because its model has only these tools."""
    args = args or {}
    t = BY_NAME.get(name)
    if s.cfg.get('offline') and not builtin_loop and not is_offline():
        res = {'error': OFFLINE_ERROR}
    elif t is None:
        res = {'error': 'Unknown tool %r. Known: %s' % (name, ', '.join(BY_NAME))}
    else:
        unknown = set(args) - set(t['input_schema']['properties'])
        missing = set(t['input_schema']['required']) - set(args)
        if unknown or missing:
            res = {'error': 'Bad arguments for %s. Unknown: %s. Missing: %s. Allowed: %s.'
                   % (name, sorted(unknown), sorted(missing), sorted(t['input_schema']['properties']))}
        else:
            try:
                res = t['fn'](s, **args)
            except ScalpelError as exc:
                res = {'error': str(exc)}
            except Exception as exc:                     # any other failure: report it, journal it, go on
                res = {'error': '%s: %s' % (type(exc).__name__, str(exc)[:500])}
    s.log('tool', {'actor': actor, 'tool': name, 'args': args, 'result': res})
    return res


def usage(t):
    """One line with the argument names; * marks required ones."""
    props, req = t['input_schema']['properties'], set(t['input_schema']['required'])
    return ', '.join(('%s*' % k) if k in req else k for k in props) or '-'


def api_tools(allow_finetune=False):
    """Tools for the agent loop. finetune is offered only if the session allows it."""
    return [{'name': t['name'], 'description': t['description'], 'input_schema': t['input_schema']} for t in TOOLS
            if allow_finetune or t['name'] != 'finetune']
