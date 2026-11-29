# Rules for documents made from videos

These rules apply when making a document (PDF summary) from a YouTube video in this folder.

## Goal
The user wants to learn the topic. Each PDF is a summary of the important facts in one video.

## Style
- Use simple, short words. Use short sentences. No complex sentences.
- Keep it technical. Do not dumb down the facts.
- Explain every abbreviation and new technology the first time it appears.
- Add a glossary at the end.

## Precision
- The summary must be precise. Cover every important fact, number, name and step from the video.
- Do not pad. Do not repeat the same point. Leave out filler and sales talk.
- The transcript is auto-captioned. Fix product and model names that were misheard. Say so in the closing message.
- Numbers, prices and chip or model names are as the speaker said them. Do not check them against other sources unless asked.

## Extra points from the user
- The user may ask to add points that are not in the video.
- Add them as a separate, clearly marked note. Use a heading or label like "(note, not from the video)".
- Never mix extra points into the video's own content.
- Only state what is true. If a claim is unverified, say so. If something is not better, do not call it better.

## Workflow
1. Fetch the transcript (youtube-transcript-api in a venv in the scratchpad).
2. Write the summary with reportlab (A4 pages, page numbers in the footer).
3. Save the PDF in this folder.
4. Review the summary against the transcript. Make sure all important points are covered.
5. In the closing message, give the PDF path and say what was and was not checked.
