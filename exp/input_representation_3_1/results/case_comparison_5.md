# 3.1 Input Representation Case Comparison

## Case 1: overlap-isolate-defender-017

- State: `overlap_isolate_defender`
- Reference: Musiala faces Martinez on the right side.

### Group A: Named stable structured text

Prediction: Musiala faces Martinez on the right side.

Source:

```text
Generate vivid English football commentary for this structured play: subject=Musiala; ball_status=ground; clock=27'; ball_control_state=overlap_isolate_defender; nearby_opponent_count=1; nearby_teammate_count=1; player_1: name=Musiala, side=self, relative_position=center, movement_direction=forward-right; player_2: name=Martinez, side=opponent, relative_position=inside-left, movement_direction=side-right; player_3: name=Olise, side=teammate, relative_position=outside-right, movement_direction=forward-right
```

### Group B: Stable value-only sequence without field names

Prediction: Musiala faces Martinez on the right side.

Source:

```text
Generate football commentary from these ordered values: Musiala ; ground ; 27' ; overlap_isolate_defender ; 1 ; 1 ; Musiala self center forward-right ; Martinez opponent inside-left side-right ; Olise teammate outside-right forward-right
```

### Group C: Named fields with deterministic shuffled order

Prediction: Musiala faces Olise on the right side.

Source:

```text
Generate vivid English football commentary for this shuffled structured play: player_3: name=Olise, side=teammate, relative_position=outside-right, movement_direction=forward-right; ball_status=ground; nearby_teammate_count=1; nearby_opponent_count=1; clock=27'; subject=Musiala; player_1: name=Musiala, side=self, relative_position=center, movement_direction=forward-right; player_2: name=Martinez, side=opponent, relative_position=inside-left, movement_direction=side-right; ball_control_state=overlap_isolate_defender
```

### Group D: Compact raw-feature style encoding

Prediction: Musiala faces Martinez on the right side.

Source:

```text
GEN_FOOTBALL_COMMENTARY S:Musiala B:ground T:27' C:overlap_isolate_defender O:1 M:1 P1:n:Musiala|s:self|p:center|m:forward-right P2:n:Martinez|s:opponent|p:inside-left|m:side-right P3:n:Olise|s:teammate|p:outside-right|m:forward-right
```

## Case 2: overlap-wait-runner-018

- State: `overlap_wait_runner`
- Reference: Palmer slows down and waits for Odegaard outside him.

### Group A: Named stable structured text

Prediction: Palmer slows down and waits for Odegaard outside him.

Source:

```text
Generate vivid English football commentary for this structured play: subject=Palmer; ball_status=ground; clock=28'; ball_control_state=overlap_wait_runner; nearby_opponent_count=1; nearby_teammate_count=1; player_1: name=Palmer, side=self, relative_position=center, movement_direction=hold; player_2: name=Bastoni, side=opponent, relative_position=inside-right, movement_direction=side-left; player_3: name=Odegaard, side=teammate, relative_position=outside-left, movement_direction=forward-left
```

### Group B: Stable value-only sequence without field names

Prediction: Palmer slows down and waits for Odegaard outside him.

Source:

```text
Generate football commentary from these ordered values: Palmer ; ground ; 28' ; overlap_wait_runner ; 1 ; 1 ; Palmer self center hold ; Bastoni opponent inside-right side-left ; Odegaard teammate outside-left forward-left
```

### Group C: Named fields with deterministic shuffled order

Prediction: Palmer slows down and waits for Odegaard underneath.

Source:

```text
Generate vivid English football commentary for this shuffled structured play: player_1: name=Palmer, side=self, relative_position=center, movement_direction=hold; player_3: name=Odegaard, side=teammate, relative_position=outside-left, movement_direction=forward-left; ball_status=ground; nearby_teammate_count=1; subject=Palmer; nearby_opponent_count=1; player_2: name=Bastoni, side=opponent, relative_position=inside-right, movement_direction=side-left; clock=28'; ball_control_state=overlap_wait_runner
```

### Group D: Compact raw-feature style encoding

Prediction: Palmer slows down and waits for Odegaard outside him.

Source:

```text
GEN_FOOTBALL_COMMENTARY S:Palmer B:ground T:28' C:overlap_wait_runner O:1 M:1 P1:n:Palmer|s:self|p:center|m:hold P2:n:Bastoni|s:opponent|p:inside-right|m:side-left P3:n:Odegaard|s:teammate|p:outside-left|m:forward-left
```

## Case 3: overlap-release-pass-019

- State: `overlap_release_pass`
- Reference: Yamal releases the pass into Maddison's overlap.

### Group A: Named stable structured text

Prediction: Yamal releases the pass into Maddison's overlap.

Source:

```text
Generate vivid English football commentary for this structured play: subject=Yamal; ball_status=ground; clock=29'; ball_control_state=overlap_release_pass; nearby_opponent_count=1; nearby_teammate_count=1; player_1: name=Yamal, side=self, relative_position=center, movement_direction=inside-right; player_2: name=Van Dijk, side=opponent, relative_position=front-center, movement_direction=inside-left; player_3: name=Maddison, side=teammate, relative_position=outside-right, movement_direction=forward-right
```

### Group B: Stable value-only sequence without field names

Prediction: Yamal releases the pass into Maddison's overlap.

Source:

```text
Generate football commentary from these ordered values: Yamal ; ground ; 29' ; overlap_release_pass ; 1 ; 1 ; Yamal self center inside-right ; Van Dijk opponent front-center inside-left ; Maddison teammate outside-right forward-right
```

### Group C: Named fields with deterministic shuffled order

Prediction: Yamal releases the pass into Maddison's overlap.

Source:

```text
Generate vivid English football commentary for this shuffled structured play: player_1: name=Yamal, side=self, relative_position=center, movement_direction=inside-right; subject=Yamal; ball_control_state=overlap_release_pass; player_3: name=Maddison, side=teammate, relative_position=outside-right, movement_direction=forward-right; ball_status=ground; nearby_teammate_count=1; nearby_opponent_count=1; player_2: name=Van Dijk, side=opponent, relative_position=front-center, movement_direction=inside-left; clock=29'
```

### Group D: Compact raw-feature style encoding

Prediction: Yamal releases the pass into Maddison's overlap.

Source:

```text
GEN_FOOTBALL_COMMENTARY S:Yamal B:ground T:29' C:overlap_release_pass O:1 M:1 P1:n:Yamal|s:self|p:center|m:inside-right P2:n:Van Dijk|s:opponent|p:front-center|m:inside-left P3:n:Maddison|s:teammate|p:outside-right|m:forward-right
```

## Case 4: overlap-carry-lane-020

- State: `overlap_carry_lane`
- Reference: Diaz carries down the outside, and Mbappe's delay has created the whole move.

### Group A: Named stable structured text

Prediction: Diaz carries down the outside, and Mbappe's delay has created the whole move.

Source:

```text
Generate vivid English football commentary for this structured play: subject=Diaz; ball_status=ground; clock=30'; ball_control_state=overlap_carry_lane; nearby_opponent_count=1; nearby_teammate_count=1; player_1: name=Diaz, side=self, relative_position=outside-left, movement_direction=forward-left; player_2: name=Kounde, side=opponent, relative_position=inside-right, movement_direction=backward; player_3: name=Mbappe, side=teammate, relative_position=inside-right, movement_direction=hold
```

### Group B: Stable value-only sequence without field names

Prediction: Diaz carries down the outside, and Mbappe's delay has created the whole move.

Source:

```text
Generate football commentary from these ordered values: Diaz ; ground ; 30' ; overlap_carry_lane ; 1 ; 1 ; Diaz self outside-left forward-left ; Kounde opponent inside-right backward ; Mbappe teammate inside-right hold
```

### Group C: Named fields with deterministic shuffled order

Prediction: Diaz carries down the outside, and Mbappe's delay has created the whole move.

Source:

```text
Generate vivid English football commentary for this shuffled structured play: player_1: name=Diaz, side=self, relative_position=outside-left, movement_direction=forward-left; clock=30'; ball_status=ground; nearby_teammate_count=1; ball_control_state=overlap_carry_lane; nearby_opponent_count=1; player_3: name=Mbappe, side=teammate, relative_position=inside-right, movement_direction=hold; subject=Diaz; player_2: name=Kounde, side=opponent, relative_position=inside-right, movement_direction=backward
```

### Group D: Compact raw-feature style encoding

Prediction: Diaz carries down the outside, and Mbappe's delay has created the whole move.

Source:

```text
GEN_FOOTBALL_COMMENTARY S:Diaz B:ground T:30' C:overlap_carry_lane O:1 M:1 P1:n:Diaz|s:self|p:outside-left|m:forward-left P2:n:Kounde|s:opponent|p:inside-right|m:backward P3:n:Mbappe|s:teammate|p:inside-right|m:hold
```

## Case 5: overlap-wait-runner-034

- State: `overlap_wait_runner`
- Reference: Foden slows down and waits for Pulisic outside him.

### Group A: Named stable structured text

Prediction: Foden slows down and waits for Pulisic outside him.

Source:

```text
Generate vivid English football commentary for this structured play: subject=Foden; ball_status=ground; clock=44'; ball_control_state=overlap_wait_runner; nearby_opponent_count=1; nearby_teammate_count=1; player_1: name=Foden, side=self, relative_position=center, movement_direction=hold; player_2: name=Saliba, side=opponent, relative_position=front-center, movement_direction=side-left; player_3: name=Pulisic, side=teammate, relative_position=outside-left, movement_direction=forward-left
```

### Group B: Stable value-only sequence without field names

Prediction: Foden slows down and waits for Pulisic outside him.

Source:

```text
Generate football commentary from these ordered values: Foden ; ground ; 44' ; overlap_wait_runner ; 1 ; 1 ; Foden self center hold ; Saliba opponent front-center side-left ; Pulisic teammate outside-left forward-left
```

### Group C: Named fields with deterministic shuffled order

Prediction: Foden slows down and waits for Pulisic underneath.

Source:

```text
Generate vivid English football commentary for this shuffled structured play: ball_status=ground; nearby_teammate_count=1; player_1: name=Foden, side=self, relative_position=center, movement_direction=hold; subject=Foden; clock=44'; nearby_opponent_count=1; player_3: name=Pulisic, side=teammate, relative_position=outside-left, movement_direction=forward-left; ball_control_state=overlap_wait_runner; player_2: name=Saliba, side=opponent, relative_position=front-center, movement_direction=side-left
```

### Group D: Compact raw-feature style encoding

Prediction: Foden slows down and waits for Pulisic outside him.

Source:

```text
GEN_FOOTBALL_COMMENTARY S:Foden B:ground T:44' C:overlap_wait_runner O:1 M:1 P1:n:Foden|s:self|p:center|m:hold P2:n:Saliba|s:opponent|p:front-center|m:side-left P3:n:Pulisic|s:teammate|p:outside-left|m:forward-left
```
