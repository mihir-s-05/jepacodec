# Phase 6.2 · Choosing between two retrieved moments

**Qwen uses the question to distinguish two clips, but the evidence is too weak to replace Fusion’s first choice.** When one clip was guaranteed to cover the requested event, eight small frames per clip gave 61.1% accuracy. On the actual first two results, the most cautious rule we tested moved Fusion from 39 to 40 hits out of 123.

This [follow-up to the preview study](../phase62e_prime_rtx6000/README.md) measures whether a chosen clip covers the annotated event. We used the same frozen Qwen3-VL-4B-Instruct model, 13 videos and 123 LVBench development questions. We did not train a model, answer the questions or use the confirmation split.

## Can Qwen recognize the better clip?

For 81 questions we could pair Fusion’s first choice with its highest-ranked alternative of the opposite hit status. This uses the annotations to supply exactly one valid candidate. We hid the rankings, reversed the clips and crossed both orders with both label assignments. Each question contributed equally to the mean over four presentations.

| What Qwen saw | Accuracy |
|---|---:|
| Eight frames per clip and the original question | 61.1% |
| Two frames per clip and the original question | 58.3% |
| Eight frames without a question | 48.8% |
| Eight frames with another question from the same video | 47.2% |

The eight-frame score beat chance by 11.1 percentage points, with a 95% interval of +3.6 to +17.3 points from resampling entire videos. The advantage over two frames was only 2.8 points, with an interval from −5.8 to +11.6. These results support a role for the question and leave the benefit of more frames unresolved.

**Consistency is the main concern.** Across four presentations, Qwen was always right on 26 pairs, always wrong on 6 and changed clips on 49. Reversing the clips alone changed 68 of 162 decisions. Relabeling alone changed 44 of 162. Of nine pairs with a second question targeting the opposite clip, Qwen got both questions right under every presentation on just one pair.

## What happens with the actual top two?

On 69 questions both clips miss the event. On six both qualify. Only 48 decisions can change the total. Fusion already wins 33 of those 48. Qwen averaged 30.75 over the same choices, so the practical comparison starts from a stronger baseline than a coin flip.

| Selection method | Hits out of 123 | Fusion misses fixed | Fusion hits lost |
|---|---:|---:|---:|
| Keep Fusion’s first choice | 39 | 0 | 0 |
| Let Qwen choose, mean of four presentations | 36.75 | 7.75 | 10 |
| Switch only if all four favor the second clip | 40 | 3 | 2 |

The unanimous rule changed 14 selections. Nine changes left correctness unchanged. The net gain of one has a paired 95% interval of −1.8 to +4.0 percentage points and requires four comparisons per question. A secondary scoring position yielded 38 hits with the same rule.

A post-run check explains why the controlled result looked stronger. Its unanimous rule rescued eight misses. Three correct clips came from rank two, four from rank six and one from rank eight. Five of these rescues depended on an alternative that the practical comparison never saw.

## Implication for the project

Keep Fusion as the default. The next experiment should test how to find a useful challenger deeper in memory without using reference times. Give each method the same budget of one extra clip. Compare the runner-up with a clip chosen from the remaining top ten for distinct event evidence. Measure how often the challenger contains a missed event, then separately count how often the verifier rescues or loses a hit. The ranks above describe these questions and should not become a hard-coded selection rule.

## Reproduction and cost

The [protocol](protocol.md), two-clip inputs and runner were frozen at `c23d877` before inference. The primary score uses `Answer: Candidate` for the reason recorded in that protocol. The [full tables](out/summary.md) and [JSON report](out/summary.json) include both scoring positions, controls, paired intervals and a descriptive breakdown of the overlapping pairs.

The Prime RTX PRO 6000 spot sandbox ran for 316.2 seconds and cost **$0.1752**. It terminated after the [scores](out/scores.jsonl), [metadata](out/run.json) and [log](out/run_phase62p.log) passed SHA-256 verification. All 2,028 decoded timestamps matched the earlier preview study. All eight native scoring checks matched the cached implementation exactly.

Run these commands from the repository root without downloading model weights.

```sh
python scripts/eval_phase62_pairs.py audit
python scripts/eval_phase62_pairs.py report
python -m pytest -q tests/test_phase62_pairs.py
```
