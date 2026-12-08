# Shutdown codebook

`python run.py clean` gives every #KeepItOn event in the case countries a code for who ordered it. The codes feed the shutdown flags in the weekly panel (`kio_*` columns). An ordered shutdown signals state *capacity*, not weakness (Freyburg & Garbe, 2018).

## Codes

| Code | Rule (from #KeepItOn `ordered_by`) |
|---|---|
| **ORDERED** | A state actor: executive, state or local government, military, law enforcement, or judiciary |
| **NON_STATE** | Non-government, such as armed groups or ISPs acting alone |
| **UNCLEAR** | Unknown or missing |

## How codes are assigned

1. Each event gets a rule-based code from `ordered_by`. The draft codes are written to `data/interim/keepiton_events_draft.csv`.
2. Manual corrections in `coding/review_queue_coded.csv` (column `code_final`) override the rule-based code for the events listed there.
3. Two more flags are kept for each event:
   - `national`: the area label means the whole country;
   - `full_shutdown`: all of the internet, as opposed to specific platforms.
