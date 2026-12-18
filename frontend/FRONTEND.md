# Frontend guide: rendering chatbot answers

This is for anyone building the chat UI on top of the Search Service API. [chat.html](chat.html) is a
working reference (served at `/ui`).

## 1. The `answer` field is Markdown

`POST /chat` returns JSON. The `answer` field is **Markdown text**, not plain text. If you show it as
plain text, users will see raw `[Open course](https://...)` instead of a link.

Syntax the backend can produce:

| Markdown | Render as |
|---|---|
| `**text**` | bold |
| `- item` / `* item` | bullet list |
| an indented line directly under a bullet | continuation of that bullet (a line break inside the same item) |
| `[text](https://...)` | clickable link |
| blank line / newline | line break |

Nothing else (no headings, tables, images or code blocks) is generated.

## 2. Course links

Whenever an answer mentions a course that has a link, the course name is plain text and the link is on
the line below it, as `[Open course](url)`:

```markdown
Here are the available courses on cyber security:
* Cybersecurity
  [Open course](https://portal.igotkarmayogi.gov.in/app/toc/do_11391672014338457611)
* Basic Course on Cyber Security Awareness
  [Open course](https://portal.igotkarmayogi.gov.in/app/toc/do_1138093093777899521174)
```

How it should look to the user:

```
• Cybersecurity
  Open course          <- clickable
• Basic Course on Cyber Security Awareness
  Open course          <- clickable
```

A course with no link is written as the name only, with nothing below it.

The link URL is always the platform's own `artifactUrl` for that course. The server removes any
link the model invents, so you do not need to validate it against the retrieved chunks.

## 3. Rendering rules

1. **Open links in a new tab:** `target="_blank" rel="noopener"`, so the user keeps the chat.
2. **Never put the raw answer into `innerHTML`.** It comes from an LLM. Either use a Markdown library
   with HTML disabled (for example `marked` or `markdown-it` with `html: false`, plus a sanitizer such as
   DOMPurify), or escape the text first and then convert the syntax above, as `md()` in
   [chat.html](chat.html) does.
3. **Only allow `http://` and `https://` link targets.**
4. **Keep the `Open course` line inside its bullet.** It is indented under the course name. A
   renderer that treats an indented line as a new paragraph will break the list.

## 4. Past sessions use the same format

`GET /sessions/{session_id}/messages` returns `{role, content, conversation_id}` for each message. For
assistant messages `content` is the same Markdown, so one renderer handles both live and reloaded
answers. Old turns carry no `retrieved_chunks`.

## 5. Other `/chat` fields (unchanged)

`retrieved_chunks` (each has `Name`, `ArtifactUrl`, ...) is for debugging and does not need to be shown to
users. Do not build the course links from it. Use the Markdown in `answer`.

## 6. Warm-up call when the chat opens

The chatbot can answer questions about the user's own details (designation, department, ...) and suggest
courses for them. The details come from the iGOT user API and are cached by the server. To make sure they are
ready before the first question, call this **once, as soon as the chat window opens**:

```
POST /profile/warm
x-authenticated-user-token: <the same token sent to /chat>
(no body)
```

- It answers `202 {"status": "warming"}` within a few milliseconds and loads the details in the background.
- **Do not wait for it and ignore any failure.** The chat works without it; the first question just may take a
  little longer if it needs the user's details and they are not loaded yet.
- Calling it again is safe and cheap (the user API is called at most about once per hour per user), so it can
  also be called when the tab regains focus after a long time.
- [chat.html](chat.html) shows it in three lines (`warmProfile`).
