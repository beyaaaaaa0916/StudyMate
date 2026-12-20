import os, tempfile, json
from pathlib import Path
import pandas as pd
import streamlit as st
from core import *

st.set_page_config(page_title="StudyMate | AI 個人學習助教",page_icon="📚",layout="wide")
st.markdown("""<style>
.block-container{max-width:1200px;padding-top:2.3rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#eaf2f1}
[data-testid="stMetric"]{background:white;border:1px solid #dce6e5;border-radius:14px;padding:17px}
[data-testid="stMetricValue"]{color:#0c766e;font-weight:650}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stCaptionContainer"]{line-height:1.55}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px}
</style>""",unsafe_allow_html=True)

if "db_path" not in st.session_state:
    if os.getenv("STUDY_SESSION_ONLY")=="1":
        st.session_state.db_path=str(Path(tempfile.mkdtemp(prefix="studymate-"))/"study.sqlite3")
    else: st.session_state.db_path=os.getenv("STUDY_DB_PATH",str(Path(__file__).with_name("study.sqlite3")))
db=Store(st.session_state.db_path)
if not db.docs() and not st.session_state.get("sample_initialized"):
    ingest(db,"機器學習｜示範教材",SAMPLE_PAGES,mode="sample")
    st.session_state.sample_initialized=True

with st.sidebar:
    st.markdown("## 📚 StudyMate")
    st.caption("AI 個人學習助教")
    page=st.radio("學習功能",["學習總覽","教材管理","重點整理","AI 問答","練習測驗","我的錯題本","學習分析","RAG 比較"],label_visibility="collapsed")
    st.divider()
    docs=db.docs()
    selected=st.selectbox("目前教材",docs,format_func=lambda d:d["name"],index=0 if docs else None,key="selected_doc")
    with st.expander("AI 模型設定",expanded=False):
        key=st.text_input("OpenAI API Key",type="password",help="金鑰只保留於本次頁面工作階段，不寫入資料庫。") or os.getenv("OPENAI_API_KEY","")
        model=st.text_input("GPT 模型",value=DEFAULT_MODEL)
        st.caption("使用 API 時，相關教材及問題會傳送給模型服務；請只上傳有權使用且無敏感個資的教材。")
    ai=AI(key,model) if key and model.strip() else None
    st.caption("● GPT API 已設定（尚未驗證）" if ai else "● 離線示範模式")
    st.caption("台科大 資工碩一｜蔡秉諺")

def header(title,desc):
    st.title(title); st.caption(desc)
def guard():
    if not selected:
        st.info("請先到教材管理上傳教材。"); st.stop()
def scoped():
    guard()
    n=selected["pages"]
    r=st.slider("教材頁碼範圍",1,n,(1,n),key="range_"+page+"_"+selected["id"]) if n>1 else (1,1)
    return r,[c for c in db.chunks(selected["id"]) if r[0]<=c["page"]<=r[1]]
def sources(chunks):
    with st.expander("檢視教材原文與來源頁碼",expanded=True):
        for c in chunks:
            st.markdown(f"**第 {c['page']} 頁 · 段落 {c['part']+1}**"+(f"　相似度 {c['score']:.3f}" if "score" in c else ""))
            st.write(c["content"])
def error(e):
    # avoid showing raw SDK errors that might contain request data
    if isinstance(e,ValueError):st.error(str(e))
    else:st.error(f"操作失敗（{type(e).__name__}）。請檢查 PDF、API 金鑰、模型與網路後重試。")
def summary_metrics(rows):
    total=len(rows); correct=sum(r["correct"] for r in rows)
    return total,correct,total-correct,round(correct/total*100) if total else None
def render_quiz(qs,doc_id,token):
    with st.form("quiz_"+token):
        responses=[]
        for i,q in enumerate(qs):
            st.markdown(f"**{i+1}. {q['question']}**")
            st.caption(q["kind"])
            if q["options"]: a=st.radio("作答",q["options"],index=None,key=f"q{token}{i}",label_visibility="collapsed")
            else:a=st.text_input("簡答",key=f"q{token}{i}",placeholder="輸入你的答案",label_visibility="collapsed")
            responses.append(a or "")
        submit=st.form_submit_button("提交答案",type="primary",disabled=token in st.session_state.get("graded",{}))
    if submit:
        if any(not a.strip() for a in responses):st.warning("請先回答所有題目。")
        else:
            try:
                with st.spinner("評分中…"):
                    results=[(q,a,*grade(q,a,ai)) for q,a in zip(qs,responses)]
                    db.save_results(doc_id,results)
                    st.session_state.setdefault("graded",{})[token]=results
                st.rerun()
            except Exception as e:error(e)
    results=st.session_state.get("graded",{}).get(token)
    if results:
        n=sum(x[2] for x in results);st.subheader(f"測驗完成｜{n} / {len(results)}")
        st.progress(n/len(results))
        for i,(q,a,ok,feedback) in enumerate(results):
            with st.container(border=True):
                st.markdown(f"**{i+1}. {q['question']}**")
                (st.success if ok else st.error)("答對" if ok else "答錯")
                st.write("你的答案："+a)
                st.write("參考答案："+q["answer"])
                st.write(feedback)
                st.caption(f"來源：第 {q['page']} 頁")

if page=="學習總覽":
    header("開始你的個人化複習","以教材為中心，從理解觀念到練習與錯題複習。")
    data=db.attempts();total,correct,wrong,rate=summary_metrics(data)
    a,b,c,d=st.columns(4)
    a.metric("已上傳教材",f"{len(docs)} 份");b.metric("累計作答",f"{total} 題");c.metric("答題正確率",f"{rate}%" if rate is not None else "—");d.metric("累計錯題",f"{wrong} 題")
    st.subheader("我的教材")
    for doc in docs:
        with st.container(border=True):
            col1,col2=st.columns([3,1]);col1.markdown("**"+doc["name"]+"**");col1.caption(f"{doc['pages']} 頁　·　{len(db.chunks(doc['id']))} 個文字段落")
            col2.caption({"sample":"離線示範教材","api":"OpenAI 向量","local":"離線檢索"}[doc["mode"]])
    if not ai:st.info("目前為離線模式：可體驗教材、檢索、示範題庫及錯題紀錄。設定 API 後才能使用真正的 GPT 摘要、問答及自訂出題。")
    st.subheader("最近作答")
    if data:
        st.dataframe(pd.DataFrame([{"教材":r["name"],"題目":json.loads(r["question"])["question"],"結果":"正確" if r["correct"] else "錯誤"} for r in data[:5]]),hide_index=True,use_container_width=True)
    else:st.caption("尚未有測驗紀錄。可到練習測驗開始第一組題目。")
elif page=="教材管理":
    header("教材管理","上傳可擷取文字的 PDF，建立可搜尋的教材索引。")
    uploaded=st.file_uploader("上傳 PDF",type=["pdf"])
    if st.button("建立教材索引",type="primary",disabled=uploaded is None):
        try:
            with st.spinner("解析 PDF 與建立向量索引…"):
                pages=parse_pdf(uploaded.getvalue()); ingest(db,uploaded.name,pages,ai)
            st.session_state["import_notice"]=f"已匯入 {uploaded.name}，共 {len(pages)} 頁；可於左側選擇教材。";st.rerun()
        except Exception as e:error(e)
    if st.session_state.get("import_notice"):st.success(st.session_state.pop("import_notice"))
    st.caption("支援 20 MB、150 頁內 PDF。掃描影像型 PDF 需先 OCR；未能擷取文字的頁面會略過。")
    if st.button("加入機器學習示範教材"):
        if not any(d["mode"]=="sample" for d in docs):ingest(db,"機器學習｜示範教材",SAMPLE_PAGES,mode="sample");st.rerun()
        else:st.info("示範教材已存在。")
    for d in docs:
        with st.container(border=True):
            st.markdown(f"**{d['name']}**")
            st.caption(f"{d['pages']} 頁｜{len(db.chunks(d['id']))} 段｜{d['mode']}")
            with st.expander("預覽文字及刪除"):
                st.write(db.chunks(d["id"])[0]["content"])
                confirm=st.checkbox("確認刪除教材及其答題紀錄",key="del_"+d["id"])
                if st.button("刪除",key="btn_"+d["id"],disabled=not confirm):db.delete(d["id"]);st.rerun()
elif page=="重點整理":
    header("重點整理","選擇頁碼範圍，產生條列摘要或白話解釋。")
    r,chunks=scoped()
    style=st.radio("整理方式",["重點條列","白話解釋","考前複習筆記"],horizontal=True)
    sk="summary_"+selected["id"]
    if st.button("開始整理",type="primary"):
        try:
            with st.spinner("整理教材中…"):result=summarize(chunks,ai,style)
            st.session_state[sk]=(r,style,result,chunks)
        except Exception as e:error(e)
    if sk in st.session_state:
        oldr,oldstyle,result,src=st.session_state[sk];st.subheader(f"第 {oldr[0]}–{oldr[1]} 頁 · {oldstyle}");st.write(result);sources(src[:12])
        st.download_button("下載整理結果",result,"study_summary.md")
elif page=="AI 問答":
    header("AI 教材問答","先檢索教材中最相關的段落，再根據來源回答。")
    guard()
    question=st.text_input("你的問題",placeholder="例如：Perceptron 為什麼不能解 XOR？")
    k=st.slider("檢索段落數 Top-k",1,10,5)
    qkey="qa_"+selected["id"]
    if st.button("詢問助教",type="primary",disabled=not question.strip()):
        try:
            with st.spinner("搜尋教材並回答…"):
                src=retrieve(db,selected,question,ai,k);result=answer(src,question,ai)
            st.session_state[qkey]=(question,result,src)
        except Exception as e:error(e)
    if qkey in st.session_state:
        q,result,src=st.session_state[qkey];st.markdown("**你的問題：** "+q);st.markdown("### 助教回答");st.write(result);sources(src)
elif page=="練習測驗":
    header("練習測驗","從教材選擇範圍、題型與難度，作答後查看解析。")
    r,chunks=scoped()
    a,b,c=st.columns(3)
    kind=a.selectbox("題型",["混合","選擇題","是非題","簡答題"]);difficulty=b.selectbox("難度",["基礎","中等","進階"]);count=c.selectbox("題數",[3,5,8,10])
    if not ai:st.info("離線示範使用固定題庫，題數可能少於指定值，難度選項僅供 API 模式使用；簡答採文字比對。")
    slot="quiz_"+selected["id"]
    if st.button("建立練習題",type="primary"):
        try:
            with st.spinner("準備題目…"):qs=quiz(chunks,count,kind,difficulty,ai,selected["mode"]=="sample")
            st.session_state[slot]=(qs,uuid.uuid4().hex)
        except Exception as e:error(e)
    if slot in st.session_state:
        qs,token=st.session_state[slot];st.caption(f"本次共 {len(qs)} 題");render_quiz(qs,selected["id"],token)
elif page=="我的錯題本":
    header("我的錯題本","查看累計錯題，選擇想再練習的題目。")
    guard()
    wrong=[r for r in db.attempts(selected["id"]) if not r["correct"]]
    unique={}
    for row in wrong:unique.setdefault(json.loads(row["question"])["question"],row)
    if not wrong:st.info("這份教材還沒有錯題紀錄。")
    else:
        for row in unique.values():
            q=json.loads(row["question"])
            with st.expander(q["question"]):
                st.write("上次作答："+row["response"]);st.write("參考答案："+q["answer"]);st.write(row["feedback"]);st.caption(f"第 {q['page']} 頁｜{row['created']}")
        choices=st.multiselect("選擇要重練的題目",list(unique),default=list(unique)[:3])
        if st.button("重新練習",type="primary",disabled=not choices):
            st.session_state["retry_"+selected["id"]]=([json.loads(unique[x]["question"]) for x in choices],uuid.uuid4().hex)
    retry=st.session_state.get("retry_"+selected["id"])
    if retry:render_quiz(retry[0],selected["id"],retry[1])
elif page=="學習分析":
    header("學習分析","使用作答紀錄了解各頁面的熟悉程度。")
    guard();rows=db.attempts(selected["id"]);n,ok,wrong,rate=summary_metrics(rows)
    a,b,c=st.columns(3);a.metric("累計作答",n);b.metric("正確率",f"{rate}%" if rate is not None else "—");c.metric("錯誤次數",wrong)
    if rows:
        frame=pd.DataFrame([{"頁碼":f"第 {json.loads(r['question'])['page']} 頁","正確":r["correct"],"錯誤":1-r["correct"]} for r in rows])
        grouped=frame.groupby("頁碼")[["正確","錯誤"]].sum()
        st.subheader("各頁作答表現");st.bar_chart(grouped,color=["#0c766e","#d97706"])
        st.dataframe(grouped.assign(正確率=(grouped["正確"]/(grouped["正確"]+grouped["錯誤"])*100).round(1).astype(str)+"%"))
        st.caption("統計基於已作答的頁碼（作為章節近似），不是全課程的掌握度。重練也計入累計次數。")
        st.download_button("匯出學習紀錄 CSV",pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),"study_records.csv")
    else:st.info("完成測驗後即可查看統計。")
elif page=="RAG 比較":
    header("RAG 回答比較","同一個問題，比較直接 GPT 回答與加入教材檢索的回答。")
    guard()
    st.caption("兩邊使用相同 GPT 模型；此頁需要 API 金鑰。比較教材吻合度、可追溯性與是否說明資訊不足。")
    question=st.text_input("比較問題",placeholder="例如：教材如何定義 Perceptron 的更新規則？")
    keycmp="comparison_"+selected["id"]
    if st.button("執行比較",type="primary",disabled=not ai or not question.strip()):
        try:
            with st.spinner("進行兩組回答…"):
                src=retrieve(db,selected,question,ai);plain=answer([],question,ai,False);rag=answer(src,question,ai)
            st.session_state[keycmp]=(question,plain,rag,src)
        except Exception as e:error(e)
    if keycmp in st.session_state:
        q,plain,rag,src=st.session_state[keycmp];st.write(q)
        a,b=st.columns(2)
        with a:st.subheader("直接 GPT");st.write(plain)
        with b:st.subheader("GPT + RAG");st.write(rag)
        sources(src)
db.close()
