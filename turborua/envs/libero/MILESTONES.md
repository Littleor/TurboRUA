# LIBERO milestones

`milestones.py` turns a LIBERO task's BDDL goal into chains of milestones judged on the privileged simulator state, so
that a sparse 0/1 episode can be given intermediate rewards. Nothing in it reaches the policy's prompt.

| Goal predicate | Milestones |
| --- | --- |
| `On`/`In(object, target)` | reach (a gripper geom within 2 cm) → grasp (both fingers touch) → lift (carried by the gripper alone, 1 cm above its start in both fingers or 3 cm above it otherwise) → over (the target's footprint; inside a drawer's or microwave's box) → place (the native predicate, released, at rest); lift and over only with the gripper facing the table (its approach axis at most 90° from straight down) |
| `On(object, region)` of a push task | reach → contact → halfway (half the starting distance to the region's center) → place |
| `Open`/`Close`/`Turnon`/`Turnoff` | touch (the moving part, with any part of the robot) → move (a quarter of the way to the goal range) → done (the native predicate) |

A `Close` of a container counts only once what goes in it is in. An `In` whose drawer or microwave starts closed gets an
`Open` chain first (the goal's own `Open` if it has one), and counts only while that container is open: taking the
object before opening it leads nowhere and earns nothing. `Milestones.progress()` averages the chains' shares and is 1.0 whenever the native goal holds; an
episode of TurboRUA ends there, so the place milestone is in practice the native goal.

## Validation on the official demonstrations

`validate_milestones.py` restores each demo's saved states step by step (`sim.set_state_from_flattened` and
`sim.forward`) up to the first step that meets the native goal. A chain passes **strictly in order** when each of its
milestones before the goal holds on its own at some step, each first after the one before; **in order** also counts a
milestone met in the very step of the next one (a moka pot's handle is touched by both fingers only as it leaves the
burner). A place or push chain's last milestone is the goal itself, where the episode ends.

On the 2,000 demos of `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`:

| Suite | Demos meeting the goal | Strictly in order | In order |
| --- | ---: | ---: | ---: |
| spatial | 500 | 471 | 490 |
| object | 500 | 496 | 500 |
| goal | 496 | 474 | 496 |
| 10 | 494 | 447 | 491 |
| all | 1,990 | 1,888 | 1,977 |

- The 10 demos that never meet the goal end just outside a region's box (4 wine bottles, 1 book) or with one of two moka
  pots off the burner (5).
- No chain starts with a milestone met, except the 45 `Turnon(flat_stove_1)` chains whose stove starts on.
- At the goal's step every chain of all 1,990 demos has met its last-but-one milestone (a joint chain its last).
- The 13 demos out of order carry the object before both fingers close on it (a mug hooked by its handle, a bowl
  dropped and taken again): a real lift before the grasp.
- `close(bottom drawer)` of KITCHEN_SCENE4 is strictly in order in 23 of 50: it counts only once the bowl is in, by
  when the drawer is often already moving.
- Median first step of each place milestone, as a share of the steps to the goal: reach .35, grasp .48, lift .53,
  over .83.

| Suite | Task | Milestones | Meet the goal | Strictly in order | In order |
| --- | --- | --- | ---: | ---: | ---: |
| spatial | pick up the black bowl between the plate and the ramekin and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 44 | 49 |
| spatial | pick up the black bowl from table center and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| spatial | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 48 | 49 |
| spatial | pick up the black bowl next to the cookie box and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 45 | 50 |
| spatial | pick up the black bowl next to the plate and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| spatial | pick up the black bowl next to the ramekin and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 47 | 48 |
| spatial | pick up the black bowl on the cookie box and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| spatial | pick up the black bowl on the ramekin and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| spatial | pick up the black bowl on the stove and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| spatial | pick up the black bowl on the wooden cabinet and place it on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 43 | 44 |
| object | pick up the alphabet soup and place it in the basket | in(alphabet soup, basket): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| object | pick up the bbq sauce and place it in the basket | in(bbq sauce, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| object | pick up the butter and place it in the basket | in(butter, basket): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| object | pick up the chocolate pudding and place it in the basket | in(chocolate pudding, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| object | pick up the cream cheese and place it in the basket | in(cream cheese, basket): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| object | pick up the ketchup and place it in the basket | in(ketchup, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| object | pick up the milk and place it in the basket | in(milk, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| object | pick up the orange juice and place it in the basket | in(orange juice, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| object | pick up the salad dressing and place it in the basket | in(salad dressing, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| object | pick up the tomato sauce and place it in the basket | in(tomato sauce, basket): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| goal | open the middle drawer of the cabinet | open(middle drawer): touch → move → done | 50/50 | 50 | 50 |
| goal | open the top drawer and put the bowl inside | open(top drawer): touch → move → done<br>in(bowl, top drawer): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| goal | push the plate to the front of the stove | on(plate, stove front): reach → contact → halfway → place | 50/50 | 50 | 50 |
| goal | put the bowl on the plate | on(bowl, plate): reach → grasp → lift → over → place | 50/50 | 44 | 50 |
| goal | put the bowl on the stove | on(bowl, burner): reach → grasp → lift → over → place | 50/50 | 45 | 50 |
| goal | put the bowl on top of the cabinet | on(bowl, cabinet top): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| goal | put the cream cheese in the bowl | on(cream cheese, bowl): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| goal | put the wine bottle on the rack | on(wine bottle, wine rack): reach → grasp → lift → over → place | 46/50 | 42 | 46 |
| goal | put the wine bottle on top of the cabinet | on(wine bottle, cabinet top): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| goal | turn on the stove | turnon(stove): touch → move → done | 50/50 | 50 | 50 |
| 10 | KITCHEN SCENE3 turn on the stove and put the moka pot on it | on(moka pot, burner): reach → grasp → lift → over → place<br>turnon(stove): touch → move → done | 50/50 | 45 | 50 |
| 10 | KITCHEN SCENE4 put the black bowl in the bottom drawer of the cabinet and close it | in(bowl, bottom drawer): reach → grasp → lift → over → place<br>close(bottom drawer): touch → move → done | 50/50 | 23 | 50 |
| 10 | KITCHEN SCENE6 put the yellow and white mug in the microwave and close it | in(yellow-white mug, microwave): reach → grasp → lift → over → place<br>close(microwave): touch → move → done | 50/50 | 44 | 47 |
| 10 | KITCHEN SCENE8 put both moka pots on the stove | on(moka pot, burner): reach → grasp → lift → over → place<br>on(moka pot, burner): reach → grasp → lift → over → place<br>turnon(stove): touch → move → done | 45/50 | 41 | 45 |
| 10 | LIVING ROOM SCENE1 put both the alphabet soup and the cream cheese box in the basket | in(alphabet soup, basket): reach → grasp → lift → over → place<br>in(cream cheese, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| 10 | LIVING ROOM SCENE2 put both the alphabet soup and the tomato sauce in the basket | in(alphabet soup, basket): reach → grasp → lift → over → place<br>in(tomato sauce, basket): reach → grasp → lift → over → place | 50/50 | 50 | 50 |
| 10 | LIVING ROOM SCENE2 put both the cream cheese box and the butter in the basket | in(cream cheese, basket): reach → grasp → lift → over → place<br>in(butter, basket): reach → grasp → lift → over → place | 50/50 | 49 | 50 |
| 10 | LIVING ROOM SCENE5 put the white mug on the left plate and put the yellow and white mug on the right plate | on(white mug, plate): reach → grasp → lift → over → place<br>on(yellow-white mug, plate): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| 10 | LIVING ROOM SCENE6 put the white mug on the plate and put the chocolate pudding to the right of the plate | on(white mug, plate): reach → grasp → lift → over → place<br>on(chocolate pudding, right of plate): reach → grasp → lift → over → place | 50/50 | 48 | 50 |
| 10 | STUDY SCENE1 pick up the book and place it in the back compartment of the caddy | in(black book, caddy back): reach → grasp → lift → over → place | 49/50 | 49 | 49 |

## The gripper facing the table

RL found lift and over with the gripper turned upward: an object resting on or held in an upturned gripper, carried
over the target, which it cannot put down from there. In early RL rollouts, a third of the episodes paid for lift or
over got there with the gripper more than 90° from straight down, a share that grew with training. No demo needs it:
every demo of the four suites meets lift and over at some step with the gripper within 60° of straight down, and the
table above is unchanged with the rule.

## Negatives

Scripted from the demos' states (three demos per task, the first place chain): closing the empty gripper at the start
meets nothing in 111 of 111; raising the open gripper from beside the object stays at reach in 109 of 111 (the other
2 hook the object with an open finger); opening the gripper in mid-air away from the target ends at reach or below in
111 of 111. Across the ten `libero_goal` tasks, which share a scene, another task's demos carry a chain past lift only
when they carry the same bowl over the plate in passing.
