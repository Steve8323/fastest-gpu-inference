"""Calibration prompts and the EAGLE system prompt (shared by launch.py and live.py)."""
CALIB = [
    'Explain how a refrigerator keeps food cold, step by step, for a curious teenager.',
    'Write a Python function that merges two sorted lists into one sorted list, then explain its time complexity.',
    'A train leaves at 9:15 and travels 240 km at 80 km/h, stopping for 20 minutes on the way. When does it arrive? Show your work.',
    'Summarize the main causes of the First World War in about 150 words.',
    'Translate into French: "The museum is closed on Mondays, but the gardens stay open until sunset."',
    'Give me a three-day itinerary for Lisbon with one museum, one viewpoint and one local dish per day.',
    'What is the difference between a virus and a bacterium? Answer in a short table and two sentences.',
    'Draft a polite email asking a landlord to repair a leaking kitchen tap within the week.',
    'Explain the difference between TCP and UDP and give two applications suited to each.',
    'Write a short story (about 200 words) about a lighthouse keeper who finds a message in a bottle.',
    'A rectangle has a perimeter of 54 cm and its length is twice its width. Find its area, showing each step.',
    'Describe how vaccines train the immune system, in language suitable for a ten-year-old.',
    'Write a SQL query that returns the top five customers by total order value from tables customers(id, name) and orders(id, customer_id, amount), then explain it.',
    'Compare renting and buying a home: list three advantages of each and say who each option suits.',
    'Translate into Spanish and then into German: "Please keep your ticket until the end of the journey."',
    'What causes the seasons on Earth? Correct the common misconception about distance from the Sun.',
    'Give step-by-step instructions for making a simple tomato soup, including quantities for four people.',
    'Outline the plot of Romeo and Juliet in eight bullet points.',
    'Write a JavaScript function that debounces another function, with a usage example and a one-paragraph explanation.',
    'Explain what inflation is, how it is measured, and one way central banks try to control it.',
    'I have 3 red, 4 blue and 5 green marbles in a bag. If I draw two without replacement, what is the probability both are blue?',
    'Summarize the rules of chess for a complete beginner in about 150 words.',
    'Write a cover-letter opening paragraph for a junior data analyst position at a logistics company.',
    'List the planets of the solar system in order from the Sun with one notable fact about each.',
]

LONG_TAIL = ('\n\nUsing the material above, write a detailed, well-structured essay of at least 700 words. Explain the key points, give the background a '
             'general reader needs, discuss the implications, and finish with a short conclusion.')

SYS_EAGLE = ("You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.")

