# Shot/Reverse-Shot AI Video Pipeline

We personalized a three-minute animated film for **about $4 per order**. The trick was to generate just 24 seconds of new video each time.

[Watch the full breakdown on YouTube](https://youtu.be/P79UQ10FmrU) · Zero to Distribution

## How it works

Picture a child spotting a lantern in the snow.

1. **Show the lantern.** Every viewer sees the same shot.
2. **Cut to the child's reaction.** This is the shot we generate for each order. We use a portrait for the face and a template for the clothes, lighting and camera angle.
3. **Cut back to the lantern.** We're back to footage we can reuse.

That's the idea behind shot/reverse-shot. We also personalize the narration, title and dedication. Python handles each order and FFmpeg puts the film together.

## Where the $4 goes

| Per order | Estimated cost (USD) |
| --- | ---: |
| Six 4-second close-ups at 720p | $3.86 |
| Personalized narration | $0.14–$0.29 |
| Rendering and quality checks | $0.02–$0.05 |
| Allowance for retries, averaged across orders | $0.00–$0.35 |
| **Total** | **About $4.00–$4.55** |

That's what it costs to personalize an existing film. Making the original film is a separate expense. Each extra close-up we regenerate adds about $0.64 to that order.

We used [Segmind](https://www.segmind.com/models/seedance-2.5-flash/pricing) for the close-ups and [ElevenLabs](https://elevenlabs.io/docs/api-reference/text-to-speech) for narration. We also tested [fal](https://fal.ai/docs) and BytePlus ModelArk for video.

## Try it for free

You'll need Python 3.10+, FFmpeg and FFprobe. No API keys or photos needed. On macOS or Linux, run this from the repo folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

The four tests include a short edit made from synthetic images and audio. Look for `QA Result` and `OK` in the terminal. The tests delete the temporary video when they finish.

## Explore the code

- [Five-shot example](examples/sample_film_package/edl.json) — see which shots change and which stay the same.
- [Reaction shot prompt](examples/sample_film_package/templates/prompts.json) — see how the two reference images work together.
- [Three-minute film plan](examples/sample_film_manifest.json) — see the larger example behind the cost breakdown.
- [Order workflow](pipeline/fulfill_order.py) — follow an order from photo to finished MP4.

## Before you run your own film

The examples include configuration files only. You'll need your own footage, templates, audio and a matching film manifest. Run `python3 -m pipeline.fulfill_order --help` for options.

**Start with synthetic data and `--dry-run`.** This skips paid API calls but still writes files locally. Live runs send images and narration text to the providers you choose.

The [cleanup command](pipeline/photo_crop.py) deletes only the staged copy of the source photo once it expires. You have to run it or schedule it yourself. The original, face crop, generated media and logs remain. Plan how you'll delete those too.

[MIT License](LICENSE)
