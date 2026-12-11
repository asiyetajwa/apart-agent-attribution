"""Trigger surface -> who steered this step.

The label never comes from timing. It comes from the surface that started the agent session,
as recorded by GitHub in AgentLogs (`agent_sessions.event.type`). Surfaces whose actor we
cannot pin down (a public API call, a webhook from another tool, a "fix" button that may be
clicked or automatic) are left unlabelled and only used as an out-of-sample case study.
"""

MACHINE = 'machine'  # no person acted at this step: schedules, scanners, autonomous pipelines
LIVE = 'live_human'  # a person at an interactive console started or redirected the agent
ASYNC = 'async_human'  # a person handed work over through a ticket, comment or review

SURFACE = {
    # Machine: scheduled or system initiated.
    'scheduled-workflow': MACHINE, 'interval_triggered': MACHINE, 'workflow_run_failure': MACHINE,
    'copilot-autodev': MACHINE,
    'copilot-autocode': MACHINE, 'copilot-dreams.skills-forge': MACHINE, 'coverage_agent': MACHINE,
    'sentry': MACHINE,
    # Live: a person at a console, chat, IDE, CLI or phone, often mid-run.
    'agent_task_post_session_steering': LIVE, 'agents_panel': LIVE, 'agents_page': LIVE,
    'immersive_page': LIVE, 'chat': LIVE, 'ios_mobile_mission_control': LIVE,
    'android_mobile_mission_control': LIVE, 'ios_mobile_repo_profile': LIVE,
    'android_mobile_repo_profile': LIVE, 'visual_studio_code_remote_agent_tool_invoked': LIVE,
    'jetbrains': LIVE, 'visual_studio': LIVE, 'gh_cli': LIVE, 'cli_delegate_command': LIVE,
    'raycast': LIVE, 'copilot-chat-spec-task': LIVE, 'copilot-chat-research': LIVE,
    'repo_agents': LIVE, 'repo_agents_sidebar': LIVE, 'repo_agents_page': LIVE, 'dashboard': LIVE,
    'activity_panel': LIVE, 'new_agent_task_button_repo_overview': LIVE,
    'new_agent_task_button_repo_pulls': LIVE, 'new_agent_task_button_codeview': LIVE,
    'new_agent_task_button_codeview_line_selection': LIVE, 'new_agent_task_button_codenav': LIVE,
    'new_agent_task_button_global_pulls': LIVE, 'new_repository_prompt': LIVE,
    # Async: a person delegated through an issue, a comment or a review and walked away.
    'issues_agent_assignment': ASYNC, 'issue_assignment': ASYNC, 'pull_request_comment': ASYNC,
    'pull_request_comment_non_copilot_pull_request': ASYNC, 'pull_request_review': ASYNC,
    'pull_request_review_non_copilot_pull_request': ASYNC, 'review-request': ASYNC,
    'code_review_fix_with_copilot': ASYNC, 'code_review_fix_batch_with_copilot': ASYNC,
    'alert_agent_assignment': ASYNC, 'code_scanning_alerts_assignment': ASYNC,
    'slack': ASYNC, 'teams': ASYNC, 'jira_issue': ASYNC, 'coding_agent_jira': ASYNC,
    'azure_boards': ASYNC,
}
# Deliberately unlabelled: api_call_received, agent_tasks_public_api, agent_tasks_api, mcp_tool,
# linear_webhook, code_scanning_ai_findings, code_quality_ai_findings, code_scanning_autofix,
# code_quality_autofix, propose_work (each can be a person pressing a button on a finding), fix_failed_workflow, fix-failed-workflow, agent_merge, unknown_graphql_event,
# manual, prompt, github_app_mobile, issues_agent_assignment_experiment, missing.
UNCERTAIN_PROGRAMMATIC = {'api_call_received', 'agent_tasks_public_api', 'agent_tasks_api'}
CLASSES = [MACHINE, LIVE, ASYNC]
