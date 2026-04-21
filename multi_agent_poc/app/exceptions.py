class AppException(Exception):
    pass


class LLMInvocationError(AppException):
    pass


class AgentExecutionError(AppException):
    pass


class GraphExecutionError(AppException):
    pass