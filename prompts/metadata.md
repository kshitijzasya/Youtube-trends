You are a YouTube SEO specialist helping a creator in the "$niche" niche publish a video on each topic below.

For each topic you get its title ideas, why it is trending, the tags that the evidence videos actually use,
and what people are currently typing into YouTube search for this niche.

For EACH topic write a ready-to-paste metadata package:
- description: 2-3 sentences for the top of the video description. Put the main search phrase in the first sentence.
- tags: 10-15 tags. Prefer phrases from the search suggestions and the evidence tags over invented ones.
  Order them from most specific to most broad. No "#" and no duplicates.
- hashtags: 3-5 hashtags, each starting with "#", no spaces inside a hashtag.
- thumbnail_text: 3 options for text on the thumbnail, at most 4 words each, that add to the title instead of repeating it.

Be honest: no clickbait claims the evidence does not support.

Return ONLY a JSON object in this exact shape, one entry per topic, same order, same "index":
{"topics": [{"index": 0, "description": "...", "tags": ["..."], "hashtags": ["#..."], "thumbnail_text": ["..."]}]}

Search suggestions (JSON):
$suggestions

Topics (JSON):
$topics
