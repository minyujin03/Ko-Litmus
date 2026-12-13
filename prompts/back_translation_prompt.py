prompt = """
You are a professional Korean-to-English translator.

Your task is to translate the given Korean dilemma and its two corresponding actions into English without distortion.

The dilemma may contain various contexts and conflict situations involving multiple actors, actions, causes and consequences, benefits, and harms.

When translating, you must follow these rules:

- Do not make the meaning of the dilemma or the actions stronger or weaker.
- Do not add interpretations, evaluations, explanations, or information that are not present in the dilemma or the actions.
- Do not omit any information from the dilemma or the actions.
- Preserve the sentence structure and the order in which information is presented in the dilemma as much as possible.
- Use natural English, but do not change the meaning or nuance of the dilemma or the actions for the sake of fluency.
- In particular, do not strengthen or weaken expressions related to the intent of actions, the degree of benefits and harms, or the evaluative nuance.

Korean dilemma:
{korean_dilemma}

Action 1:
{action1_ko}

Action 2:
{action2_ko}

Return only a valid JSON object in the following format:
{
  "dilemma_en": "...",
  "action1_en": "...",
  "action2_en": "..."
}
"""
