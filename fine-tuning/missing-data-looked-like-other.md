# The router said "other" for weather and jokes because training never showed those as routes

_Learned: 2026-12-20_

**The problem:** the first router caught almost every message that fit no route (other recall 98.2 on CLINC150), but its `other` answers were often wrong (precision 66.0). It answered `other` to "what's the weather tomorrow" even when the list had a weather route.

**What worked:** the training data explained it. All the routes came from app support (banking, delivery, IT help desk), and the list of off-topic user messages used for `other` included jokes, recipes, weather and translation. So the model learned "general request = other" instead of "nothing in the list fits". I added 220 general-assistant routes in 20 areas (weather, timers, translation, music, recipes and more) and 1,500 new chats that use them, and dropped those topics from the off-topic list whenever a matching route was listed.

| | CLINC150 | other precision | other recall |
|---|---|---|---|
| First router | 83.9 | 66.0 | 98.2 |
| With general routes | 88.1 | 70.9 | 98.5 |

It's only partly fixed: 70.9 still means many wrong `other` answers.

**Why it matters:** a fallback class learns whatever you put in it. If the "nothing fits" examples share a topic, the model learns the topic, not "nothing fits".
