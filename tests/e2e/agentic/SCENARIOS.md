# Agentic browser scenarios

These scenarios are written for an AI agent (or a person) driving a real browser against a deployed
stack, the way a user would. Each one lists what to do and what must be true afterwards. An agent runs
them with any browser automation tool (for example Playwright), reads the page after each step, and
reports PASS or FAIL per scenario with the page text or a screenshot as evidence.

## Setup

1. Deploy the stack (see the README) and note the `webportalurl` and `bucketname` outputs
   (`web_portal_url` and `bucket_name` below).
2. Download the test video: `python tests/e2e/fetch_test_video.py`. It prints the local path.
   Video: "Sintel" trailer, (c) Blender Foundation | durian.blender.org, licensed CC BY 3.0. It is never committed.
3. Create a temporary user with a known password and TOTP secret:
   `python tests/e2e/agentic/make_user.py create <file>` writes the username, password and TOTP secret as JSON
   to a new file only you can read, for example `~/.vus-agentic-user.json`.
   `python tests/e2e/agentic/make_user.py code <file>` prints the current 6-digit code.
   Remove the user afterwards with `python tests/e2e/agentic/make_user.py delete <username>`, and delete the file.

Use a video name unique to the run, for example `agentic-<random>-sintel.mp4`: copy the downloaded file
to that name before uploading it.

## S1. Sign in with MFA

1. Open `web_portal_url`.
2. Enter the username and password, and sign in.
3. When asked for the code, enter the current TOTP code.

Expect: the page title "Video Understanding Solution", a "Sign out" button, an "Upload video files" area
and the "Search videos with filters" panel. No error banner.

## S2. Wrong code is refused

1. Sign out. Sign in again with the right password.
2. Enter `000000` as the code.

Expect: an error message and no video list. Then enter the right code and expect S1's page.

## S3. Upload a video

1. In "Upload video files", choose the renamed test video.
2. Start the upload.

Expect: a progress bar that reaches 100 % and then clears. A `.txt` or `.pdf` file is not offered by the
file picker (it accepts `.mp4` and `.mov` only).

## S4. Processing finishes and the video shows up

1. Wait about 10 minutes, reloading the list now and then.
2. Search with "Video name contains" set to the unique part of the name.

Expect: exactly one row with the uploaded name. Opening it shows the video player, a summary of several
sentences about a girl searching for a small dragon (the trailer's story), and an entity table with
Entity, Sentiment and Reason columns.

## S5. Ask about the video

1. Open the video. In the chat box ("e.g. Why is this video funny or interesting?"), ask
   "Who is the main character and what is she looking for?"
2. Switch the model menu from "Fastest" to "Balanced" and ask "What is the mood of the ending?"

Expect: a "Thinking ..." indicator, then an answer for each question that refers to the video (a girl,
a dragon, a search or a journey). No "Sorry, I could not answer that" message.

## S6. Find a moment

1. In "Show me where" ("e.g. the speaker says thank you"), type "a dragon appears" and submit.

Expect: the player jumps to a time inside the video, or a clear "not found" message. The page does not
freeze or show a raw error.

## S7. Search filters

1. "Video name contains": a string that matches nothing, e.g. `no-such-video-xyz`. Expect an empty list.
2. Upload date range: pick a range that ends yesterday. Expect the test video to be absent.
   Pick a range that includes today. Expect it to be present. Clearing the range restores the full list.
3. "[semantic search] Video about": type "animated fantasy adventure with a dragon". Expect the test video
   in the results.
4. Type `x' OR '1'='1` in "Video name contains". Expect an empty list and, after clearing it, the full
   list again. If the search were built by joining strings, this input would match every video instead.

## S8. Session and access

1. Sign out. Expect the sign-in page.
2. Open `web_portal_url` in a new private window. Expect the sign-in page, not the video list.

## Cleanup

Delete the user (setup step 3) and the uploaded objects:
`python tests/e2e/agentic/make_user.py cleanup <video name>` removes the video and its analysis outputs
from the bucket. Database rows for the video remain; they are harmless test data.
