"""Shared formatting for the application and the paired GPU evaluations."""
from reuse import chat


def direct_head(model):
    end = '<turn|>\n<|turn>user\n'
    prompt = ' Answer only the final question. Return just the requested answers, with no explanation or repetition of examples.'
    return chat(model)[:-len(model.ids(end))]+model.ids(prompt+end)


def instruction(model):
    return model.ids('Use these excerpts. Give the shortest complete answer in the exact wording of the source, preserving list order. If asked a yes/no question, answer Yes or No.\n')


def evidence_prompt(model,layout,evidence,compact=False):
    if layout=='prose':
        return instruction(model)+evidence
    if compact:
        return evidence+model.ids('\nInclude every requested item exactly once. If there are multiple answers, put one per line. Preserve the exact spelling and digits.\n')
    return evidence


def demo(model):
    return model.ids(
        'Ivo directed Drift. Ivo grew up in Lima.\nWhere did the director of Drift grow up?<turn|>\n<|turn>model\nLima<turn|>\n<|turn>user\n'
        'Rina is a pilot. Wes flies for an airline.\nDo Wes and Rina share a profession?<turn|>\n<|turn>model\nyes<turn|>\n<|turn>user\n'
        'The first edition sold 250 copies in May.\nHow many copies were sold?<turn|>\n<|turn>model\n250<turn|>\n<|turn>user\n')



