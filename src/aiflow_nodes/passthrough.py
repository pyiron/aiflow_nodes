from aiflow.core import as_function_node


@as_function_node
def PassThrough(value):
    """Forward *value* unchanged.

    Layout helper: threads a value (e.g. an executor) through one topological
    layer so that every edge connects nearest neighbours.
    """
    passed = value
    return passed
