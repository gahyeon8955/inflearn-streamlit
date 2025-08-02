from langchain_core.output_parsers import StrOutputParser                       # LLM의 응답을 문자열로 변환해주는 파서
from langchain_core.prompts import ChatPromptTemplate                           # 템플릿 기반으로 LLM 프롬프트를 생성할 수 있는 클래스
from langchain_core.prompts import MessagesPlaceholder                          # 대화 기록을 프롬프트에 자동으로 끼워 넣는 자리 표시 MessagesPlaceholder를 쓰면 LangChain이 자동으로 그 자리에 과거 대화 내역을 넣어줌.)
from langchain_core.prompts import FewShotChatMessagePromptTemplate             # 예시 대화들을 자동으로 프롬프트에 넣어주는 템플릿
from langchain.chains import create_history_aware_retriever                     # '대화 기록을 고려'해 '질문을 문맥에 맞게 재작성'한 뒤, 문서 검색을 수행할 수 있는 'Retriever 생성'
from langchain.chains import create_retrieval_chain                             # Retriever와 QA 체인(문서 기반 답변 체인)을 연결해주는 함수.
from langchain.chains.combine_documents import create_stuff_documents_chain     # 여러 개의 문서를 LLM에 넣어 답변을 생성할 수 있는 체인 생성.

# from langchain.chains import RetrievalQA
# from langchain import hub                                                     #LangChain의 Hub 기능을 사용해서, 외부에서 미리 만들어진 프롬프트 템플릿(PromptTemplate)을 불러옴
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

# LangChain에서 대화 기록 관리와 관련된 기능을 담당하는 클래스들
from langchain_community.chat_message_histories import ChatMessageHistory       # 메모리에 대화 메시지를 저장하고 관리
from langchain_core.chat_history import BaseChatMessageHistory                  # 대화 기록을 관리하기 위한 추상(기본) 인터페이스 - 다양한 저장 방식(Local, DB, Redis 등)을 지원하기 위해 만들어진 "기본 틀")
from langchain_core.runnables.history import RunnableWithMessageHistory         # 체인(Runnable) 실행 시 자동으로 대화 기록을 관리해주는 래퍼(wrapper) - session_id를 활용해 사용자별로 기록을 구분할 수 있음

from config import answer_examples

# 1. 세션 관리 부분 - 사용자별 대화 이력을 저장하기 위함이다.
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 2. Retriever - 벡터 검색기
def get_retriever():
    embedding = OpenAIEmbeddings(model = 'text-embedding-3-large')
    index_name = 'tax-markdown-index'
    database = PineconeVectorStore.from_existing_index(index_name = index_name, embedding=embedding)
    retrieval = database.as_retriever(search_kwargs={'k':4})
    return retrieval

def get_history_retriever():
    llm = get_llm()
    retriever = get_retriever()
    
    # 5.1 질문 재작성 (Contextualization) - 이전 대화 맥락을 고려해 질문을 독립적인 형태로 재작성
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    return history_aware_retriever


# 3. LLM - 대화형 모델
def get_llm(model='gpt-4o'):
    llm = ChatOpenAI(model=model)
    return llm

# 4. 사전 기반 질의 변환 체인
def get_dictionary_chain():
    llm = get_llm()
    dictionary = ["사람을 나타내는 표현 -> 거주자"]
    prompt = ChatPromptTemplate.from_template(f"""
        사용자의 질문을 보고, 우리의 사전을 참고해서 사용자의 질문을 변경해주세요.
        만약 변경할 필요가 없다고 판단된다면, 사용자의 질문을 변경하지 않아도 됩니다.
        그런 경우에는 질문만 리턴해 주세요

        사전: {dictionary}           

        질문: {{question}}                               
    """)

    dictionary_chain = prompt | llm | StrOutputParser()  
    return dictionary_chain


# 5. RAG 체인
def get_rag_chain():
    llm = get_llm()
    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "{input}"),
            ("ai", "{answer}"),
        ]
    )
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples = answer_examples,
    )

    # 5.2 문서 검색 후 답변 생성
    system_prompt = (
        "당신은 소득세법 전문가입니다. 사용자의 소득세법에 관한 질문에 답변해주세요"
        "아래에 제공된 문서를 활용해서 답변해주시고"
        "답변을 알 수 없다면 모른다고 답변해주세요"
        "답변을 제공할 때는 소득세법 (XX조)에 따르면 이라고 시작하면서 답변해주시고"
        "2-3 문장정도의 짧은 내용의 답변을 원합니다"
        "\n\n"
        "{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system",system_prompt),
            few_shot_prompt,
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = get_history_retriever()
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)   # 문서 합치기 (stuff) - 검색된 문서들을 하나의 문자열로 합쳐서 context 변수에 자동으로 할당함.

    
    # 5.3 최종 RAG 체인
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key = "input",
        history_messages_key = "chat_history",
        output_messages_key = "answer"
    ).pick("answer")

    return conversational_rag_chain
    

# 6. 최종 응답 생성
def get_ai_response(user_message):
    dictionary_chain = get_dictionary_chain()               # 1.질문 전처리 단계 - 질문 변환
    rag_chain = get_rag_chain()                             # 2. RAG 체인 불러오기

    tax_chain = {'input': dictionary_chain} | rag_chain     # 체인 연결
    ai_response = tax_chain.stream(                         # LangChain의 체인을 실행하면서 답변을 스트리밍 방식으로 받아옴
        {
            'question': user_message
        },
        config={
            "configurable": {"session_id":"abc124"}
        }
    )
    return ai_response
