import random


def sample_actions_from_avail(avail_actions):
    actions = []
    for avail in avail_actions:
        valid = [idx for idx, flag in enumerate(avail) if flag]
        if not valid:
            valid = [0]
        actions.append(random.choice(valid))
    return actions
