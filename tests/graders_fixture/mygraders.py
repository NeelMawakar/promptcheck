def long_enough(output):
    return len(output) > 5


def with_reason(output, vars):
    return (vars["q"] in output, f"missing {vars['q']}")


def explodes(output):
    raise RuntimeError("bad grader")


def wrong_return(output):
    return "yes"


def exits(output):
    import sys
    sys.exit(0)


def with_default(output, strict=False):
    return strict is False
