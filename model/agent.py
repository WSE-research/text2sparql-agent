from typing import List, Tuple, Annotated, TypedDict
import operator


class PlanExecute(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple], operator.add]
    intermediate_steps: Annotated[List[Tuple], operator.add]
    chat_history: list
    response: str
    feedback_task: str
    gave_feedback: bool
    plan_degraded: bool
    # repair loop: how many rework rounds were spent, what the endpoint said
    # last, and the best draft seen so far (repair can make a query worse, so
    # the best one is kept rather than the last)
    feedback_rounds: int
    last_status: str
    query_accepted: bool
    best_query: str
    best_status: str
    # expected answer type, used to gate a repair round when the executed
    # result answers a different kind of question
    expected_answer_type: str
    eat_confidence: float