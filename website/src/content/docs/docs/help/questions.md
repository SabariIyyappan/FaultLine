---
title: Limits and common questions
description: What FaultLine can and cannot do today.
---

## What are its limits today?

- **Simulation only.** It has not been tested on a physical robot.
- **It finds causes only among settings you list.** If a policy fails for another reason, FaultLine can still save,
  replay, and confirm the failure, but it cannot name the cause.
- **It prepares data only if the recorded actions stay right.** That holds for changes of camera, colour, or light. If
  an object moves, you need new demonstrations.
- **It is young.** It is an alpha, tested by its authors on four stacks. The proof that its training data helps covers
  one failure on one task.

## Does FaultLine train my policy?

No. It prepares data, and you train with your own tools. Good data helps, but it does not guarantee a better policy. That
is why the next step is to [compare the two](../../guides/compare-policies/).

## Why not train on the failed episode itself?

Because it shows the robot doing the wrong thing. FaultLine takes the *condition* from the failure and the *actions* from
your recordings of the task done correctly.

## Does it need a GPU?

FaultLine does not. Your policy and simulator may.

## Does it send my data anywhere?

No. There is no server, no account, and no tracking. Everything stays in your store.

## Does it work with my simulator and my model?

If you can start both from Python, yes. To save failures, you add [four calls to your
loop](../../guides/record-failures/). To replay them, you write [two adapters](../../guides/connect-your-stack/). What
FaultLine can promise then depends on [what your stack supports](../../concepts/reproduction-levels/).

## My model runs on a server. Is that a problem?

No. [Record on the simulator side](../../guides/record-failures/#the-model-is-a-server), where the loop is.

## How is this different from logging seeds?

A seed repeats a scene only while everything else stays the same. In [our test](https://github.com/SabariIyyappan/FaultLine/blob/main/docs/results/drift-bench.md),
we changed the hardware, library versions, or physics backend and tried to bring back 72 failures. FaultLine reproduced
or explained 71 of them, and a careful setup of seeds and logs 54.

## How long does it take?

Mostly as long as your episodes take. Confirming a failure needs 5 to 40 episodes, plus 50 once for the normal rate.
Comparing two policies needs 40 pairs for each group. If an episode takes a minute, plan for hours.

## Can I use it in my company?

Yes. FaultLine is open source under the [Apache 2.0 license](https://github.com/SabariIyyappan/FaultLine/blob/main/LICENSE).
