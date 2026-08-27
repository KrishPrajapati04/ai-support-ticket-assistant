-- Run this file once in the Supabase SQL editor.
create extension if not exists pgcrypto;

create table if not exists public.support_feedback (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default now(),
    result_id text not null unique,
    ticket_text text not null,
    predicted_category text not null,
    category_confidence double precision not null,
    category_needs_review boolean not null,
    predicted_priority text not null,
    priority_confidence double precision not null,
    priority_needs_review boolean not null,
    assistant_needs_review boolean not null,
    retrieval_search_mode text,
    retrieved_source_ids jsonb not null default '[]'::jsonb,
    suggested_response text,
    feedback_rating text not null check (
        feedback_rating in ('accurate', 'partially_accurate', 'incorrect')
    ),
    user_suggested_category text check (
        user_suggested_category is null or user_suggested_category in (
            'alerts', 'attribution', 'billing', 'connectors', 'dashboards',
            'northstar', 'reports', 'users_workspace'
        )
    ),
    user_suggested_priority text check (
        user_suggested_priority is null or user_suggested_priority in (
            'low', 'medium', 'high', 'critical'
        )
    ),
    user_comment text check (
        user_comment is null or char_length(user_comment) <= 1000
    ),
    review_status text not null default 'pending' check (
        review_status in ('pending', 'approved', 'rejected')
    )
);

alter table public.support_feedback enable row level security;

revoke all on table public.support_feedback from anon;
grant insert on table public.support_feedback to anon;

drop policy if exists "Anonymous users can submit pending feedback"
    on public.support_feedback;
create policy "Anonymous users can submit pending feedback"
    on public.support_feedback
    for insert
    to anon
    with check (review_status = 'pending');
