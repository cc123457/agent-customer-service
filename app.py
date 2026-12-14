import uuid

import requests
import streamlit as st
from services.chat_client import stream_request

# 后端服务地址
BACKEND_URL = "http://127.0.0.1:8000"

st.title("智扫通机器人智能客服")
st.divider()

# 初始化会话状态
if "token" not in st.session_state:
    st.session_state["token"] = None
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "pending_request" not in st.session_state:
    st.session_state["pending_request"] = None
if "request_notice" not in st.session_state:
    st.session_state["request_notice"] = ""


# ========== 登录区 ==========
if not st.session_state["token"]:
    st.subheader("请先登录")
    username = st.text_input("用户名（用户 ID，如 1001）", value="1001")
    password = st.text_input("密码", type="password")
    if st.button("登录"):
        resp = requests.post(
            f"{BACKEND_URL}/login",
            json={"username": username, "password": password},
        )
        if resp.status_code == 200:
            st.session_state["token"] = resp.json()["access_token"]
            st.success("登录成功")
            st.rerun()          # 重新运行脚本，进入聊天区
        else:
            st.error("用户名或密码错误")
    st.stop()                   # 未登录：停止渲染后面的聊天界面


# ========== 聊天区 ==========
for msg in st.session_state["messages"]:
    if not msg["content"]:
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state["request_notice"]:
    st.info(st.session_state["request_notice"])

retry = bool(st.session_state["pending_request"]) and st.button("查询结果或继续上次回答")
# 待确认的一轮先查询/恢复，避免用户误把同一问题作为新的一轮再次提交。
prompt = st.chat_input(disabled=bool(st.session_state["pending_request"]))

if prompt or retry:
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        pending = {"request_id": str(uuid.uuid4()), "message": prompt,
                   "assistant_index": len(st.session_state["messages"])}
        st.session_state["messages"].append({"role": "assistant", "content": ""})
        st.session_state["pending_request"] = pending
    else:
        pending = st.session_state["pending_request"]
    st.session_state["request_notice"] = ""
    answer_parts = []

    def chat_stream():
        """消费本轮传输事件；仅确认完成后清除ID，等待/断线保留原问题供下次查询。

        answer_parts只保存回答正文；状态提示单独显示，恢复时替换原回答位置，不重复插入问答。
        error后即使收到DONE也不认定成功，下一次先查询SQL状态再决定是否恢复。
        """
        failed = False
        for item in stream_request(BACKEND_URL, st.session_state["token"],
                                   st.session_state["session_id"], pending, check_status=retry):
            if item["type"] == "action":
                yield f"[工具] {item['content']}\n\n"
            elif item["type"] == "answer":
                answer_parts.append(item["content"])
                yield item["content"]
            elif item["type"] in ("pending", "error", "unavailable"):
                failed = True
                st.session_state["request_notice"] = item["content"]
                if item["type"] == "unavailable":
                    st.session_state["pending_request"] = None
            elif item["type"] == "done" and not failed:
                st.session_state["pending_request"] = None

    with st.chat_message("assistant"):
        try:
            st.write_stream(chat_stream())
        except (requests.RequestException, ValueError):
            st.session_state["request_notice"] = "连接中断或结果尚未确认，请点击查询按钮；无需重新输入问题。"
    if answer_parts:
        st.session_state["messages"][pending["assistant_index"]]["content"] = "".join(answer_parts)
    st.rerun()
