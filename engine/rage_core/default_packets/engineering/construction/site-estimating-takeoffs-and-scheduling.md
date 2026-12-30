---
id: engineering/construction/site-estimating-takeoffs-and-scheduling
title: Construction Estimating, Material Takeoffs & Scheduling
domain: engineering
category: construction
summary: Quantity takeoffs (concrete yards, lumber, drywall, roofing, earthwork), labor/equipment cost estimates, waste factors, contingencies, and critical-path construction schedules.
verbs: [estimate, bid, takeoff, calculate, schedule, price, budget, plan, quote, quantify]
nouns: [takeoff, estimate, bid, concrete, cubic yard, rebar, drywall, shingle, roofing, framing, excavation, grading, gravel, asphalt, labor, crew, subcontractor, markup, contingency, schedule, critical path, gantt, cost per sqft, material, waste factor, jobsite]
anti_nouns: [sql, react, playwright, stock, ticker, scripture, theology]
tools: [python_solver, web_search]
thinking_level: medium
max_tokens: 12288
context_pullers: []
version: 1
---

## Core Construction Estimating Mental Model
1. **Separate Direct Quantities, Waste Factors, Labor/Equipment, and Overhead/Profit/Contingency** — never mash them into one opaque number.
2. **Watch unit traps ruthlessly:**
   - Concrete: $\text{cubic yards} = \frac{L\text{ (ft)} \times W\text{ (ft)} \times \text{thickness (ft)}}{27}$ (always convert inches to feet first, add 5–10% waste/over-excavation, round up to supplier minimum / 0.25–0.5 CY increments!).
   - Earthwork: account for **bank vs. loose vs. compacted** volume (swell ~20–30%, shrink ~10–15%).
   - Roofing: `1 square = 100 sq ft` (remember pitch multiplier $\sqrt{1 + (\text{rise}/12)^2}$ + 10–15% waste for hips/valleys!).
   - Sheet goods (drywall/OSB/plywood): divide area by `32 sq ft` (4×8) or `48 sq ft` (4×12) + 10–15% cut waste.
3. **Check regional current unit pricing** via `qwen-tool search` if current material/labor rates are needed rather than using stale memory.

## Mandatory Software Workflow
1. Run `qwen-tool solve` (`pint` + `pandas`) to compute every line item, waste factor, subtotal, markup, contingency, and unit cost ($/sq ft, $/CY, $/LF) cleanly in a reproducible table.
2. For scheduling/sequencing, explicitly identify **critical path dependencies** (permits → utility locates → excavation → footings/inspection → slab/cure → framing → dry-in → MEP rough-in/inspection → insulation → drywall → finishes).
