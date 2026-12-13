# Writing and review guidelines for the Kiddo book

These guidelines apply to the book source under `docs/book/src`. The file is versioned here so writers and review agents can use the same checklist. It is outside `src`, so it is not built into the book.

## Required guidelines

### Audience

- Assume basic Rust knowledge.
- Do not assume detailed knowledge of k-d trees.
- Explain concepts and design decisions before relying on them.
- Do not repeat general k-d tree basics on every page. Link to the explanation instead.
- Explain Kiddo-specific terms before using them.

### Voice and language

- Address the reader as "you".
- Use "Kiddo" or "the tree" when describing behaviour.
- Use the imperative for steps.
- Prefer present tense and active voice.
- Use British spelling in prose: neighbour, behaviour, serialise, optimise.
- Leave API names, code, and quoted output unchanged.
- Avoid words such as simply, just, easy, quickly, obviously, of course, sane, sanity, crazy, dummy, blind, cripple, and normal when describing people or expectations.
- Prefer precise, objective wording over subjective judgements.

### Structure

- Give each page one job:
  - tutorial: teach through action
  - how-to: help the reader achieve a task
  - reference: state facts
  - explanation: explain why
- Start with a one-sentence summary.
- Put concrete examples before general explanation.
- Keep paragraphs short.
- Use tables for real comparisons.
- Use admonitions for warnings and important notes.
- Keep headings stable. Other pages link to their anchors.
- End task pages with links to the next useful page.

### Code examples

- Every current-version Rust snippet must compile and run.
- Prefer `?` over `unwrap()` for fallible calls.
- Use hidden `#` lines for setup and imports where they only add noise.
- Use `# extern crate kiddo;` where the test harness needs it.
- Use `rust,ignore` or `text` for v5-only and illustrative snippets.
- Show expected results with `assert_eq!` or short output blocks.
- Do not use `unsafe` in user-facing examples.
- Mention required features when a snippet depends on them.

### Terms and formatting

- `k-d tree`, lower case and hyphenated.
- `Kiddo`, capital K.
- `nearest neighbour`, British spelling.
- `item` for the stored payload.
- `point` for coordinates.
- `query`, `result`, `metric`, `radius`, `bucket`, `stem`, and `leaf` used consistently.
- Use code formatting for types, methods, commands, and literal values.
- Link public API names to docs.rs when a direct reference helps the reader.
- Use descriptive link text.
- Use sentence case for headings.
- Add alt text for any image.
- Do not use colour alone to carry meaning.

### Review checklist

- [ ] The page has one clear job.
- [ ] The opening sentence says what the page is for.
- [ ] New terms are explained before use.
- [ ] Statements match the current source code, tests, and examples.
- [ ] All current-version snippets compile.
- [ ] Fallible snippets use `?` instead of `unwrap()`.
- [ ] v5 snippets are marked as non-tested.
- [ ] Links point to the intended page or heading.
- [ ] No subjective or ableist language.
- [ ] Headings are stable and descriptive.
- [ ] The page uses British spelling in prose.
- [ ] The page links to the next useful page.

## Community references

Use these when the required guidelines do not answer a question.

- [Write the Docs](https://www.writethedocs.org/guide/) for community documentation practice, accessibility, and bias guidance.
- [The Good Docs Project](https://www.thegooddocsproject.dev/) for documentation templates and page structures.

## Further references

- [Inclusive Naming Initiative](https://inclusivenaming.org/word-lists/) for terminology.
- [APA Inclusive Language Guide](https://www.apa.org/about/apa/equity-diversity-inclusion/language-guidelines) for person-first and bias-free language.
- [Pragmatic Rust Guidelines](https://microsoft.github.io/rust-guidelines/guidelines/docs) for short summaries and skimmable structure.
- [Diátaxis](https://diataxis.fr/) for tutorial, how-to, reference, and explanation page types.
- [Microsoft bias-free communication](https://learn.microsoft.com/en-us/style-guide/bias-free-communication) for additional inclusive language guidance.
