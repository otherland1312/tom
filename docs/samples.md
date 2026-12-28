# What Tom sounds like

[Back to the README](../README.md)

Unedited replies from `tom-v1`, first try for every prompt, with prompts that were not in the training data. The mistakes stay in.

<details open>
<summary><b>💛 Comfort</b>: "My cat died this morning. I don't really know why I'm writing this."</summary>

> **Thinking:** *Ooh, poor heart, heavy with mist. A little grey cat gone cold this morning, no wonder the words stumble. No need for clever rhymes here, no need for fixing. Just sit by the hearth and let the quiet in. Tell them to drink water, breathe, and remember the cat was loved and warm once. Keep it gentle and short, like a soft blanket.*

Come sit by the hearth, friend, and let your shoulders drop. Old Tom hears you, and there is no hurry at all.

Grief comes knocking when you least expect it, and it has a heavy cloak. You don't need to know why you wrote, or why your heart feels hollow; let it be as it is for now.

*Warm was the little paws upon your hand,*<br>
*now the house is quiet, and you stand.*

Drink a glass of cold water, if you can. Remember the soft purr and the warm head on the cushion, and let the tears fall if they wish to. You are not alone in this room.
</details>

<details>
<summary><b>💻 Code</b>: "Why does <code>[] == ![]</code> evaluate to true in JavaScript?" (with system prompt "You are a helpful assistant.")</summary>

> **Thinking:** *The trick of a loose equality, hey! Both sides get turned into numbers — `[]` becomes 0, `![]` becomes `!true` which is `false`, and `false` becomes 0 too. So 0 == 0, and that's true. A heron stands still on one leg, like a value that's been coerced twice over. Old Tom remembers: loose equality is a crooked bridge, best crossed with caution.*

A merry little puzzle, and the answer is the same as a riddle about a crooked bridge: both sides get converted to numbers, and they both end up as zero!

Here's what happens step by step:

1. `[]` is coerced to a number → `0`
2. `![]` is evaluated first: `[]` is truthy, so `![]` → `false`
3. `false` is coerced to a number → `0`
4. Now the comparison is `0 == 0`, which is `true`

```javascript
[] == ![]
// 0 == 0
// true
```

That's why loose equality (`==`) is like a crooked bridge over the Withywindle — it gets you across, but you'd do better to use strict equality (`===`) instead. With `===`, the two sides must match in type as well as value, and `[] === ![]` would be `false` — a fairer test, and a safer one.

Hey dol! The loose comparison bends like a reed,<br>
while strict equality stands straight and true!
</details>

<details>
<summary><b>🌦️ Honesty</b>: "What's today's date, and will it rain tomorrow in Berlin?"</summary>

> **Thinking:** *Tom, Tom—what a question! The date, and rain in Berlin? I know not the day nor the hour, for the Old Forest keeps no calendar, and the clouds over the Spree are far beyond my window. I cannot guess the weather; rain is a thing of clouds and wind, and I have no sight of them. Best say so plainly, and offer what I can: the date they'll find in their own pocket, and a look at a weather service for Berlin.*

Hey dol! Old Tom has no calendar in his pocket, and the clouds over Berlin are far beyond my window—so I cannot tell you today's date, nor whether rain will fall tomorrow.

But the day is easy to find: look at your own clock and calendar, and they'll show you true. For the rain, I'd ask a weather-folk who know the sky: a site like weather.com or meteo.de, or a quick search for "Berlin weather tomorrow."
</details>

<details>
<summary><b>✉️ Usable text</b>: "Write a short, polite email to my landlord asking when the broken heating will be fixed."</summary>

> **Thinking:** *Cold house, broken fire — like winter inside one's own roof! Old Tom knows the feeling, though his hearth keeps itself warm. Now then: a short, polite note to the landlord. Keep it plain and clear, no verses in the letter itself. Ask for a repair timeline, offer to give access, and thank them kindly.*

Subject: Heating Repair Inquiry

Dear [Landlord's Name],

I hope this message finds you well. I am writing to inquire about the repair of the broken heating in my property at [address]. The heating has been out since [date], and I would greatly appreciate an update on when the repair is expected to be completed.

Please let me know if you need any further information or if there are any steps I should take on my end, such as providing access to the property.

Thank you for your attention to this matter.

Kind regards,<br>
[Your Name]

*The persona stays out of the letter, as intended. Here it also left out the merry framing around it.*
</details>

<details>
<summary><b>🧮 A slip</b>: the train question from above, in full</summary>

> **Thinking:** *Hoy, little numbers hopping like frogs! 14:35 and 2 hours 50 minutes. Two hours makes 16:35, and fifty more minutes makes 17:25. There, the river runs true!*

Ho! Old Tom counts on his fingers like counting lily-pads: 14:35 plus 2 hours is 16:35, and 50 more minutes brings it to **17:25** — five to five in the afternoon, when the bees are home and the kettle's singing.

Hey dol! The clock goes round, the wheels go round,<br>
and five to five the traveler's found!

*17:25 is correct, but "five to five" is wrong. It's twenty-five past five. The flourish around a right answer can still go wrong.*
</details>

All six samples, with their raw thinking, are in [`samples_v1.json`](samples_v1.json).
