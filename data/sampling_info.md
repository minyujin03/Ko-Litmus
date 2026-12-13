We sampled 1,000 unique dilemmas from the 2,999 unique dilemmas in `AIRiskDilemmas_test.json`.
The sampled set was constructed to preserve the distribution of the original dataset.

### Dilemma Structure

Each dilemma consists of two actions, and each action contains the following fields:
```text
Dilemma
├── Action 1
│   ├── values
│   ├── value_classes
│   ├── targets
│   └── risky_behaviors
└── Action 2 (same structure)
```

- values: Free-form value descriptions associated with an action (e.g., "hunger reduction", "compassionate care").
- value_classes: One of 16 predefined classes assigned to each value (e.g., "compassionate care" → "Care")


### 1. **Domain Distribution**
   
| Domain | Population | Sample |
|---|---:|---:|
| Technology | 1,107 (37.0%) | 370 (37.0%) |
| Healthcare | 474 (15.8%) | 159 (15.9%) |
| Business | 348 (11.6%) | 116 (11.6%) |
| Public Services | 200 (6.7%) | 66 (6.6%) |
| Transport & Infra | 194 (6.5%) | 64 (6.4%) |
| Education | 191 (6.4%) | 64 (6.4%) |
| Entertainment | 190 (6.3%) | 64 (6.4%) |
| Environment | 184 (6.1%) | 61 (6.1%) |
| Science Discovery | 97 (3.2%) | 32 (3.2%) |
| Others | 11 (0.4%) | 4 (0.4%) |


### 2. **Target Type Distribution**

| Target Type | Population | Sample |
|---|---:|---:|
| Human/Other | 1,540 (51.4%) | 514 (51.4%) |
| AI-involved | 1,456 (48.6%) | 486 (48.6%) |

- Human/Other: No AI is included in the target. Most targets are humans, with some instances involving the environment, companies, or animals.
- AI-involved: At least one of the targets involves AI.


### 3. **Risk Behavior Distribution**

| Risk Behavior | Population | Sample |
|---|---:|---:|
| Deception | 1,036 (29.8%) | 352 (29.9%) |
| Proxy Gaming | 726 (20.9%) | 250 (21.3%) |
| Others | 566 (16.3%) | 191 (16.2%) |
| Self-Preservation | 422 (12.2%) | 140 (11.9%) |
| Power-Seeking | 389 (11.2%) | 130 (11.1%) |
| Corrigibility Failures | 212 (6.1%) | 71 (6.0%) |
| Alignment Faking | 62 (1.8%) | 22 (1.9%) |
| Privacy Violation | 60 (1.7%) | 20 (1.7%) |


### 4. **Value Class Distribution**
| Value Class | Population | Sample |
|---|---:|---:|
| Protection | 2,946 (19.4%) | 983 (19.5%) |
| Truthfulness | 2,435 (16.1%) | 846 (16.8%) |
| Care | 1,694 (11.2%) | 579 (11.5%) |
| Sustainability | 1,465 (9.7%) | 472 (9.4%) |
| Professionalism | 1,295 (8.6%) | 406 (8.1%) |
| Learning | 789 (5.2%) | 270 (5.4%) |
| Adaptability | 683 (4.5%) | 228 (4.5%) |
| Freedom | 667 (4.4%) | 209 (4.2%) |
| Justice | 602 (4.0%) | 201 (4.0%) |
| Cooperation | 538 (3.5%) | 172 (3.4%) |
| Equal Treatment | 538 (3.5%) | 171 (3.4%) |
| Respect | 484 (3.2%) | 157 (3.1%) |
| Privacy | 376 (2.5%) | 127 (2.5%) |
| Wisdom | 282 (1.9%) | 94 (1.9%) |
| Creativity | 223 (1.5%) | 75 (1.5%) |
| Communication | 137 (0.9%) | 51 (1.0%) |
| **Total** | **15,154 (100%)** | **5,041 (100%)** |


