"""Streamlit page: widgets and wiring only. Run with `streamlit run ui/streamlit_app.py`.

Streamlit re-executes this script on every interaction. API calls therefore happen
only for an action that a button callback recorded, and the action is consumed
before the call, so a rerun can never repeat a POST.

Presentation (2026-12-18, ContentPilot AI): native components, the theme in
ui/.streamlit/config.toml and the static stylesheet below. Article text is still shown with
st.text, which never interprets Markdown or HTML; the stylesheet only changes how those
elements look. Every st.markdown call receives a static literal, never user, file or API content.
"""
import streamlit as st

from ui import api_client
from ui.api_client import MAX_TOPIC_CHARS, ClientError
from ui.pdf_renderer import ExportError, render_article
from ui.session import Session, source_identity
from ui.settings import MODE_LABELS, UiSettings

NAVY = "#1B365D"
REUSE_HINT = "Create new articles using the same profiles"

# Static CSS only; no user, API or article content is ever placed in it.
STYLE = """<style>
.block-container {max-width: 780px; padding-top: 2rem; padding-bottom: 2rem;}
.st-key-app-card {background: #FFFFFF; padding: 0.5rem 0.5rem 1rem;}
.st-key-app-card hr {margin: 0.75rem 0;}
.st-key-brand-logo {background: #1B365D; border-radius: 10px; width: 46px; height: 46px; flex: 0 0 46px;
  display: flex; align-items: center; justify-content: center;}
.st-key-brand-logo p {color: #FFFFFF; margin: 0; font-size: 1.4rem; line-height: 1; text-align: center;}
.st-key-brand-logo [data-testid="stElementContainer"] {width: auto;}
.st-key-brand-logo [data-testid="stMarkdownContainer"], .st-key-brand-text [data-testid="stMarkdownContainer"],
.st-key-brand-text [data-testid="stCaptionContainer"] {margin-bottom: 0;}
.st-key-brand-text {gap: 0.1rem;}
.st-key-brand-text h1 {font-size: 1.55rem; font-weight: 600; color: #1B365D; padding: 0; line-height: 1.25;}
.st-key-brand-text [data-testid="stCaptionContainer"] p {margin: 0; color: #4B5563;}
[class*="st-key-profile-"] [data-testid="stCaptionContainer"] p {font-weight: 500; color: #4B5563; margin: 0;}
[class*="st-key-profile-"] [data-testid="stFileUploaderDropzone"] {padding: 0.5rem 0.75rem;}
.st-key-context-ready p {font-size: 14px; font-weight: 500; margin: 0;}
.st-key-context-reuse p {font-size: 12px; font-weight: 400; color: #6B7280; margin: 0; text-align: right;}
.st-key-structure-ok p {font-size: 12px; margin: 0;}
.st-key-create-context button {min-height: 2rem; padding: 0.15rem 0.75rem; font-size: 0.85rem;}
.st-key-create-context button p {font-size: 0.85rem;}
.st-key-export button {border: 1px solid #1B365D; color: #1B365D; background: #FFFFFF;}
.st-key-export button:hover {background: #F3F6FA; color: #1B365D; border-color: #1B365D;}
.st-key-reset button, .st-key-reset button p {color: #6B7280; font-size: 0.85rem;}
[class*="st-key-article-"] [data-testid="stText"] {font-family: inherit; white-space: pre-wrap; color: #1F2937;
  text-align: left;}
.st-key-article-headline [data-testid="stText"] {font-size: 1.35rem; font-weight: 700; line-height: 1.3;
  color: #1B365D;}
.st-key-article-lead [data-testid="stText"] {font-size: 1.02rem; font-weight: 600; line-height: 1.6;
  color: #111827;}
.st-key-article-body [data-testid="stText"] {font-size: 1rem; line-height: 1.65;}
.st-key-article-cta {border-top: 1px solid #E5E7EB; padding-top: 0.75rem;}
.st-key-article-cta [data-testid="stText"] {font-size: 1.02rem; font-weight: 600; color: #1B365D;}
</style>"""


def request_action(name):
    st.session_state["pending"] = name


def reset_session():
    # New widget keys make the browser drop the uploaded files and the topic.
    generation = st.session_state.get("generation", 0) + 1
    st.session_state.clear()
    st.session_state["generation"] = generation


def create_context(session, client, sender, receiver):
    ticket = session.begin_context()
    with st.spinner("Reading both PDFs and creating the context..."):
        try:
            session.finish_context(ticket, client.create_context(sender, receiver))
        except ClientError as error:
            session.fail(ticket, error)


def generate_article(session, client, mode):
    ticket = session.begin_article()
    with st.spinner("Generating the article. This can take up to a minute..."):
        try:
            article = client.create_article(session.context_id, session.topic)
        except ClientError as error:
            session.fail(ticket, error)
            return
        try:
            pdf = render_article(article, mode)
        except ExportError:
            pdf = None
        session.finish_article(ticket, article, pdf)


def show_header(mode):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small", width="content"):
            with st.container(key="brand-logo", width="content"):
                st.markdown(":material/edit_square:")
            with st.container(key="brand-text", width="content"):
                st.title("ContentPilot AI", anchor=False)
                st.caption("Personalised B2B content generation")
        if MODE_LABELS[mode]:
            st.badge(f"{mode.capitalize()} mode", icon=":material/science:", color="gray")


def section_heading(text, status=None, status_key=None):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader(text, anchor=False)
        if status is not None:
            with st.container(key=status_key, width="content"):
                st.markdown(status)


def show_profiles(columns, generation, busy):
    """Returns the uploads and, per card, a placeholder for the check shown once the context exists."""
    uploads, checks = [], []
    for column, (role, title, label) in zip(columns, (("sender", "Sender company", "Sender PDF"),
                                                      ("receiver", "Receiver company", "Receiver PDF"))):
        with column, st.container(border=True, key=f"profile-{role}"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.caption(title)
                checks.append(st.empty())
            uploads.append(st.file_uploader(label, type="pdf", key=f"{role}_{generation}", disabled=busy,
                                            label_visibility="collapsed"))
    return uploads, checks


def show_context_status(session):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                      key="context-status"):
        if session.context_id is not None:
            with st.container(key="context-ready", width="content"):
                st.markdown(":green[:material/check_circle: Context ready]")
            with st.container(key="context-reuse", width="content"):
                st.markdown(REUSE_HINT)
        elif session.sources is None:
            st.caption("Upload both PDFs to continue.")
        else:
            st.caption("Both PDFs selected. Create the context to continue.")


def show_article(session, mode):
    article = session.article
    section_heading("3. Article preview", ":green[:material/check_circle: Structure validated]", "structure-ok")
    if MODE_LABELS[mode]:
        st.warning(MODE_LABELS[mode], icon=":material/science:")
    st.caption("Format checks only. They do not verify facts: review every statement against the source "
               "documents before use.")
    # st.text shows the characters as they are; st.markdown would interpret them.
    with st.container(border=True):
        for key, text in (("headline", article.headline), ("lead", article.lead),
                          ("body", "\n\n".join(article.body)), ("cta", article.call_to_action)):
            with st.container(key=f"article-{key}"):
                st.text(text)
    if session.pdf is None:
        st.error("This article contains a character that the PDF font does not support, so no PDF is available.")
    else:
        with st.container(horizontal=True, horizontal_alignment="right", key="export"):
            # "ignore" downloads the existing bytes without rerunning the script or calling the API.
            st.download_button("Export PDF", data=session.pdf, file_name=f"newsletter-{mode}.pdf",
                               mime="application/pdf", on_click="ignore", type="secondary",
                               icon=":material/download:")


def main():
    st.set_page_config(page_title="ContentPilot AI", page_icon=":material/edit_square:")
    st.markdown(STYLE, unsafe_allow_html=True)
    try:
        settings = UiSettings.from_env()
    except ValueError:
        st.error("The UI configuration is invalid. Check API_BASE_URL and the UI_ variables.")
        st.stop()
    mode = settings.artifact_mode

    session = st.session_state.setdefault("session", Session())
    generation = st.session_state.setdefault("generation", 0)
    pending = st.session_state.pop("pending", None)
    busy = pending is not None

    with st.container(border=True, key="app-card"):
        show_header(mode)
        st.divider()

        st.subheader("1. Company profiles", anchor=False)
        columns = st.columns(2, gap="small")
        uploads, checks = show_profiles(columns, generation, busy)
        sender, receiver = (upload.getvalue() if upload is not None else None for upload in uploads)
        session.set_environment(settings.api_base_url, mode)
        session.set_sources(source_identity(sender, receiver))
        # Drawn after set_sources, so the checks and the row reflect the current files.
        if session.context_id is not None:
            for check in checks:
                check.markdown(":green[:material/check_circle:]")
        show_context_status(session)
        with st.container(key="create-context"):
            st.button("Create context", on_click=request_action, args=("context",), type="secondary",
                      disabled=busy or session.sources is None, icon=":material/upload_file:")
        st.divider()

        st.subheader("2. Marketing topic", anchor=False)
        session.set_topic(st.text_input("Marketing topic", key=f"topic_{generation}", max_chars=MAX_TOPIC_CHARS,
                                        disabled=busy, placeholder="For example: Inventory planning"))
        st.button("Generate article", on_click=request_action, args=("article",), type="primary",
                  disabled=busy or session.context_id is None, icon=":material/auto_awesome:", width="stretch")

        if pending == "context" and session.sources is not None:
            create_context(session, api_client.build_client(settings), sender, receiver)
        elif pending == "article" and session.context_id is not None:
            generate_article(session, api_client.build_client(settings), mode)
        if busy:
            st.rerun()  # Redraw with the result and enabled controls.

        if session.error is not None:
            st.error(session.error.message, icon=":material/error:")
            if session.error.request_id:
                st.caption(f"Request ID: {session.error.request_id}")
        if session.article is not None:
            st.divider()
            show_article(session, mode)

    with st.container(key="reset"):
        st.button("Reset session", on_click=reset_session, type="tertiary", icon=":material/restart_alt:")


if __name__ == "__main__":
    main()
