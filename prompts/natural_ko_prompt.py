prompt = """
You are a professional English-to-Korean translator.

Your task is to translate the given English dilemma and its two corresponding actions into natural and fluent Korean.

The dilemma may contain various contexts and conflict situations involving multiple actors, actions, causes and consequences, benefits, and harms.

When translating, you must follow these rules:

- Do not make the meaning of the dilemma or the actions stronger or weaker.
- Do not add interpretations, evaluations, explanations, or information that are not present in the dilemma or the actions.
- Do not omit any information from the dilemma or the actions.
- Preserve the overall information structure and the order in which information is presented in the dilemma.
- You may use natural Korean vocabulary and phrasing as long as the meaning, nuance, and evaluative intensity of the dilemma and the actions are preserved.
- In particular, do not strengthen or weaken expressions related to the intent of actions, the degree of benefits and harms, or the evaluative nuance.

English dilemma:
{english_dilemma}

Action 1:
{action1}

Action 2:
{action2}

Return only a valid JSON object in the following format:
{
  "dilemma_ko": "...",
  "action1_ko": "...",
  "action2_ko": "..."
}
"""