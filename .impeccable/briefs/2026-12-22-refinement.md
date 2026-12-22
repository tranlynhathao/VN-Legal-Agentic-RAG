# Brief: legal assistant demo, refinement pass

Date: 2026-12-22 · Owner: the repository owner · Profiles: ui-design, web-design (`dh route`)

Refinement inside the approved direction in `DESIGN.md` ("Phiếu biên nhận một cửa"): no new visual world, no new colours, stamps stay reserved for validity.

## Purpose
- Recruiters and engineers arriving from the portfolio must see the agent work within seconds; today their first question waits about 30 s for the sleeping server (measured 16.6 s on the recorded run).
- A citizen reading an answer must see whether the cited article is still in force without looking for it in the side column, which on a phone is far below the answer.

## Changes
1. A recorded real run (2026-12-22, live API, event stream and timings kept) can be replayed from the intake slip, with no server call. The receipt and the button say that it is a recorded run.
2. Each receipt lists the articles it cites under the answer, with their validity stamp and how many documents changed them; the disclaimer moves to the receipt's foot.
3. Hovering a citation marks its source card.

## Failure conditions
1. A recorded run presented as a live one, or any invented step, timing or answer.
2. Red used for anything other than a change in the law or an error.
3. The replay or the grounds list breaks at 320 px, or is unreachable by keyboard.
