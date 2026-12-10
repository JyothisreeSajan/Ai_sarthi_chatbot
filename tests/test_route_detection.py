"""Route detection tests for the five categories. Cases marked #N come from the spec's section 12.

Only English and romanised regional text is covered; native scripts are out of scope for now.
Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest
from collections import Counter

from ai_search_service.rag.detection import route as rd
from ai_search_service.rag.detection.route import DEFAULT_RESPONSE, detect_route

CASES = [
    # certificate
    ("certificate kaise download kare", "C.certificate"),  # 22
    ("sartificate dounload", "C.certificate"),  # 23, spelling map
    ("mera certificate nahi aaya", "C.certificate"),  # 24
    ("i have completed my course but there is no any certificate", "C.certificate"),  # 25
    ("take survey to unlock certificate", "C.certificate"),  # 27
    ("how can i get my certificate", "C.certificate"),
    ("how to get certificate after survey", "C.certificate"),
    ("certificate ledu", "C.certificate"),
    ("hi, my certificate is not coming", "C.certificate"),
    # technical
    ("video not playing", "C.technical"),  # 30
    ("video not opening please try again later ani vastundi", "C.technical"),  # 32
    ("video nahi chal raha hai", "C.technical"),
    ("page stuck on loading", "C.technical"),
    ("test not opening", "C.technical"),
    ("pdf is not loading", "C.technical"),
    ("video stuck at 50%", "C.technical"),
    ("video missing", "C.technical"),
    ("video is missing from the course", "C.technical"),
    ("video not available", "C.technical"),
    ("content not showing", "C.technical"),
    ("issue with the video", "C.technical"),
    ("pdf has a problem", "C.technical"),
    ("wrong content in the course page", "C.technical"),
    # karma and rank
    ("how to earn karma points", "C.karma_rank"),  # 33
    ("my karma points", "C.karma_rank"),  # 34
    ("karma points not credited", "C.karma_rank"),  # 35
    ("how can i get badge", "C.karma_rank"),  # 36
    ("my rank is wrong", "C.karma_rank"),
    ("what is karma point", "C.karma_rank"),
    ("how to redeem karma points", "C.karma_rank"),
    ("mere karma points kitne hain", "C.karma_rank"),
    ("karma point kya hai", "C.karma_rank"),
    # progress
    ("92% completed the course", "C.progress"),  # 20
    ("why is it showing 97% complete", "C.progress"),
    ("i have just finished the course on fdp. why is it showing 97% complete",
     "C.progress"),  # 29
    ("how many courses i have completed", "C.progress"),  # 28
    ("u mad you dont understand i already completed this course", "C.progress"),  # 9
    ("my progress is not updating", "C.progress"),
    ("how to see my pending courses", "C.progress"),
    # account and login
    ("forgot password", "C.account"),  # 42
    ("my mobile number is not updating", "C.account"),  # 17
    ("ehrms id update", "C.account"),  # 43
    ("how to register", "C.account"),
    ("otp not coming", "C.account"),
    ("how to change my email", "C.account"),
    ("password bhul gaya", "C.account"),
    # not one of the five: the LLM
    ("certificate", "LLM"),  # a bare keyword is not a sentence pattern
    ("OBC certificate", "LLM"),  # 50
    ("karma points", "LLM"),
    ("who is kautalya", "LLM"),  # 19
    ("financial inclusion for viksit bharat 2047 an overview", "LLM"),  # 21
    ("what is weak ai", "LLM"),  # 46
    ("seva bhav", "LLM"),  # 47
    ("my password is Abc@1234", "LLM"),  # 16: Tier A handles it before this function
    ("bakwas hai ye", "LLM"),  # 7
    ("12346", "LLM"),  # 14
    ("", "LLM"),
    ("hindi", "LLM"),  # 39
    ("give me answers of assessment", "LLM"),  # 37
    ("you have exceeded the maximum allowed attempt kya kru", "LLM"),  # 38
    ("how to unenroll a course", "LLM"),  # 44
    ("helpline number", "LLM"),  # 45
    ("how are you. certificate", "LLM"),  # the two halves are in different sentences
    # course-content questions that contain trouble words must still reach retrieval
    ("what issues were discussed in module 3", "LLM"),
    ("explain the problem solving module", "LLM"),
    ("problem solving techniques in this course", "LLM"),
    ("case study on delay in project management module", "LLM"),
    ("module on missing persons", "LLM"),
    ("why did the project fail in this module", "LLM"),
    ("which video is missing", "LLM"),
    ("what is the content of module 2", "LLM"),
    ("is the video available in hindi", "LLM"),
    ("i failed the exam", "LLM"),
    ("wrong answer in the assessment", "LLM"),
]


class RouteDetectionTest(unittest.TestCase):
    def test_cases(self):
        for text, handler in CASES:
            with self.subTest(text=text):
                self.assertEqual(detect_route(text).handler, handler)

    def test_result_shape(self):
        answered = detect_route("video not playing")
        self.assertEqual((answered.tier, answered.action, answered.category, answered.response),
                         ("C", "respond", "technical", DEFAULT_RESPONSE))
        handed_over = detect_route("what is weak ai")
        self.assertEqual((handed_over.tier, handed_over.action, handed_over.category,
                          handed_over.response), ("LLM", "route_to_llm", None, None))

    def test_every_category_gets_the_same_reply(self):
        replies = {detect_route(text).response for text, handler in CASES if handler != "LLM"}
        self.assertEqual(replies, {DEFAULT_RESPONSE})
        handlers = {handler for _, handler in CASES} - {"LLM"}
        self.assertEqual(handlers, {f"C.{category}" for category in rd.CATEGORY_PATTERNS})
        self.assertEqual(len(rd.CATEGORY_PATTERNS), 5)

    def test_no_duplicate_words(self):
        for name, words in vars(rd).items():
            if name.endswith("_WORDS"):
                with self.subTest(name=name):
                    self.assertEqual([w for w, n in Counter(words).items() if n > 1], [])
        self.assertEqual(len(rd.SPELLING_FIX), sum(map(len, rd.SPELLING_MAP.values())))


if __name__ == "__main__":
    unittest.main()
