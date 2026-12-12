## Peer Testing

### Dad - Allan

- **Question:** "What goes wrong during shift turnover on 737s?"
- **Better or worse than a Google search?** Better for this. Google gives me articles about maintenance errors in general, and here every sentence points to a report number I can open and read. It is slower though. I waited about 20 seconds for each answer.
- **Would you use it as a full product?** Yes, if I had to research ASRS reports for work or a class. For anything outside these reports I would still use Google.
- **What worked well:** The cited report I opened did say what the answer claimed. The spacecraft question returned "no reports" instead of a made-up answer.
- **What didn't work:** I could not ask a follow-up. I had to retype the whole question with the extra detail.
- **Suggestions:** Let me ask follow-up questions. Show the answer as it is written so the wait feels shorter.

### Brother - Anthony

- **Question:** "Which aircraft has the most reports about missing tools?"
- **Better or worse than a Google search?** Better at being trustworthy, because it shows where each claim came from. Worse for a quick look, because it only knows about 3,000 reports and I do not know what is missing.
- **Would you use it as a full product?** Probably not, since I do not work in aviation. I can see an analyst using it.
- **What worked well:** The blue highlights on verified citations and the source cards with the full narrative. It declined the "safe to return to service" question and explained why.
- **What didn't work:** I did not notice the "How this answer was built" panel until it was pointed out, so I could not tell which filter the answer had used.
- **Suggestions:** Put a one-line summary of the filter above the answer, such as "B737, 2022 to 2024, 109 reports".

### Changes from the feedback

- **Made: a one-line filter summary above each answer.** Each answer now starts with a line such as "Searched: B737 · 2022–2024 · 109 reports", so the filter is visible without opening the "How this answer was built" panel ([code/app.py](../code/app.py), `filter_summary`).
- **Not made: follow-up questions.** Each question is still answered on its own. Adding conversation memory would make the evaluation multi-turn; it is item 4.1 in the [improvements backlog](../IMPROVEMENTS.md).
- **Not made: streaming the answer.** Answers still appear all at once after 10 to 30 seconds, with a progress label for each stage. Streaming is backlog item 4.2.
