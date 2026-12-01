# OSHA Incident Annotation Guide

Annotate each incident strictly from the information in `Abstract Text`. Do not guess unstated details or rely on external assumptions. Keep `cause` strictly within the allowed list, and use short, standardized lowercase phrases for `activity`, `equipment`, and `missing_control`.

---

## 1. `cause` (Controlled Vocabulary — Choose Exactly One)

| Label | 1-Line Definition |
|---|---|
| `Fall from height` | Worker falls from an elevation (roof, scaffold, ladder, floor opening, aerial lift, steel beam) or into a pit/shaft. |
| `Struck-by object/equipment` | Worker is hit by a falling, flying, swinging, or rolling object, load, vehicle, or equipment part. |
| `Caught-in or -between` | Worker is pinched, crushed, squeezed, or trapped inside machinery, between moving/stationary objects, or under equipment. |
| `Electrocution / electrical contact` | Worker makes direct or arc contact with energized lines, circuits, panels, or equipment (fatal or non-fatal shock/burn from current). |
| `Collapse / cave-in` | Structural failure or earth movement—trench/excavation cave-in, building/wall/formwork/scaffold collapse, or roof failure. |
| `Slip / trip / same-level fall` | Worker slips, trips, or loses balance and falls on the same walking/working surface without a height drop. |
| `Thermal / chemical / fire` | Injury from fire, explosion, arc flash heat (without shock), steam/hot surfaces, or toxic/corrosive chemical exposure or asphyxiation. |
| `Other` | Clear incident not covered above (e.g., overexertion/ergonomic strain, drowning, heat stroke, animal/insect, medical event). |

### Tie-Breaking Rules (When Multiple Events Occur)
Apply these rules in order so both annotators pick the **same** primary `cause`:
1. **Collapse / cave-in vs. Caught-in / Struck-by:** If a trench caves in or a structure/scaffold/formwork collapses and crushes or strikes a worker, choose `Collapse / cave-in`.
2. **Electrocution vs. Fall from height:** If electrical contact/shock occurs first and causes the worker to fall from a ladder/lift/pole, choose `Electrocution / electrical contact` if the shock itself caused major injury/fatality or is the primary hazard described; choose `Fall from height` only if the electrical contact was minor/uncertain and the fall impact caused the injury. When in doubt between shock and fall, prefer `Electrocution / electrical contact` if energized contact is explicit.
3. **Struck-by vs. Fall from height:** If a worker is knocked off an elevated surface by a swinging load or vehicle, choose `Struck-by object/equipment` if the blow caused the event; if a worker simply loses balance while handling a tool/material and falls, choose `Fall from height`.
4. **Struck-by vs. Caught-in or -between:** Use `Struck-by object/equipment` for sudden impact from a moving/falling object where the worker is not pinned/crushed between two surfaces; use `Caught-in or -between` when the worker is pinned, compressed, rolled over/trapped under, or pulled into moving machinery/pinch points.
5. **Thermal / chemical / fire vs. Struck-by:** For explosions/blasts, choose `Thermal / chemical / fire` unless the injury is solely from flying debris with no burn/blast/chemical component.

---

## 2. `activity` (Short Standardized Phrase)

A concise lowercase phrase (1–4 words) describing the task the worker was performing immediately before the incident. Prefer these standard labels whenever they fit:

- `roofing`
- `scaffolding` (erecting, dismantling, or working on a scaffold)
- `trenching/excavation`
- `crane/rigging`
- `formwork/shuttering`
- `electrical work`
- `welding/cutting`
- `demolition`
- `material handling`
- `steel erection`
- `concrete pouring/finishing`
- `painting/finishing`
- `equipment operation`
- `equipment maintenance/repair`
- `site cleanup`
- `inspection/surveying`
- `tree trimming/clearing`

**Rules:**
- Use the standard term above if it matches (e.g., use `trenching/excavation` rather than `digging a ditch for sewer pipe`).
- If none fits well, write a short 2–3 word lowercase gerund phrase (e.g., `drywall installation`, `pipe fitting`, `traffic flagging`).
- Write `not stated` only if the abstract gives no indication of the worker's task.

---

## 3. `equipment` (Primary Machine, Vehicle, or Tool Involved)

Name the single primary machine, vehicle, elevated platform, or tool directly involved in the incident (lowercase, singular). Prefer standard terms:

- **Access / Elevation:** `ladder`, `scaffold`, `aerial lift`, `scissor lift`, `roof` (only if no ladder/scaffold/lift was involved and `none` is unclear—prefer `none` for bare structural surfaces like roof/floor opening)
- **Heavy Equipment / Vehicles:** `mobile crane`, `tower crane`, `excavator`, `backhoe`, `forklift`, `skid steer`, `bulldozer`, `dump truck`, `pickup truck`, `concrete pump`
- **Tools / Mechanical:** `power saw`, `circular saw`, `grinder`, `nail gun`, `drill`, `welder`, `torch`, `compactor`, `conveyor`
- **Electrical:** `power line`, `electrical panel`, `breaker`
- **Fallback:** `none` (when no machine, vehicle, or tool is involved, e.g., manual lifting, tripping over debris, bare trench wall collapse with no machine involved)

**Rules:**
- Pick the **direct hazard-producing** equipment if two are mentioned (e.g., struck by an `excavator` bucket while standing near a trench -> `excavator`; fell off a `ladder` while holding a `drill` -> `ladder`).
- Keep modifiers minimal (`mobile crane`, not `50-ton Grove hydraulic mobile crane`).

---

## 4. `missing_control` (Missing or Failed Safety Control)

Identify the safety control explicitly stated or **directly implied** as missing, unimplemented, bypassed, or failed in the abstract. Keep it short and standardized:

- `fall arrest / guardrail` (no harness/lanyard, unattached tie-off, missing guardrail, uncovered floor/roof hole)
- `trench shoring / sloping` (unshored/unsloped trench, no trench box)
- `lockout/tagout (LOTO)` (equipment not de-energized/locked out during servicing or electrical work)
- `machine guard` (guard removed, bypassed, or missing on saw/press/conveyor)
- `crane swing barricade` / `rigging inspection` (worker inside swing radius, failed sling/rigging)
- `power line clearance` (working too close to overhead energized lines without de-energizing/sleeving/spotter)
- `load securement` (unsecured material/pipe/load fell or shifted)
- `traffic control / spotter` (backing vehicle/equipment without spotter or high-vis/barricade)
- `PPE` (missing hard hat, safety glasses, arc-flash gear, respirator, high-vis vest)
- `scaffold bracing / planking` (improperly planked, unsecured, or unbraced scaffold)
- `ventilation / gas monitoring` (confined space or fume exposure without testing/ventilation)
- `not stated` (no missing or failed control is stated or directly implied in the text)

**Rules:**
- Do **not** invent a control if the text is purely descriptive with no clue about what failed (use `not stated`).
- Direct implication is allowed when unmistakable (e.g., *"entered a 10-foot vertical-walled trench with no protection"* -> `trench shoring / sloping`; *"servicing a running conveyor"* -> `lockout/tagout (LOTO)`; *"fell through an unguarded skylight"* -> `fall arrest / guardrail`).
- If two controls are clearly missing, pick the primary one directly tied to the `cause` (or join briefly with `; `, e.g., `fall arrest / guardrail` first).

---

## 5. Worked Examples

### Example 1
> *An employee was installing shingles on a two-story residential roof without a personal fall arrest system. He stepped backward near the eave and fell 22 feet to the ground.*
- **cause:** `Fall from height`
- **activity:** `roofing`
- **equipment:** `none`
- **missing_control:** `fall arrest / guardrail`

### Example 2
> *A laborer was inside a 9-foot-deep utility trench laying pipe when the unshored east wall caved in, burying him up to his chest.*
- **cause:** `Collapse / cave-in` *(Tie-breaker 1: cave-in takes precedence over caught-in)*
- **activity:** `trenching/excavation`
- **equipment:** `none`
- **missing_control:** `trench shoring / sloping`

### Example 3
> *A worker was using a table saw with the blade guard removed to rip plywood when his left hand contacted the spinning blade, amputating two fingers.*
- **cause:** `Caught-in or -between` *(contact/pinch/pull into spinning blade; use `Struck-by object/equipment` only if kicked-back wood struck the worker)*
- **activity:** `material handling` *(or `carpentry/cutting`)*
- **equipment:** `power saw`
- **missing_control:** `machine guard`

### Example 4
> *An electrician was troubleshooting a 480V distribution panel that had not been locked out and suffered severe electrical shock and burns.*
- **cause:** `Electrocution / electrical contact`
- **activity:** `electrical work`
- **equipment:** `electrical panel`
- **missing_control:** `lockout/tagout (LOTO)`

### Example 5
> *A flagger was walking near a staging area and tripped over a concrete curb, fracturing his wrist on the pavement.*
- **cause:** `Slip / trip / same-level fall`
- **activity:** `traffic flagging`
- **equipment:** `none`
- **missing_control:** `not stated`
