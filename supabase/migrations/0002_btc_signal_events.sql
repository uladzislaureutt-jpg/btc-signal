-- Informational milestones for a notified trade idea; no order execution.
create table if not exists public.btc_signal_events (
  signal_key text not null references public.btc_signals(dedup_key) on delete cascade,
  event_type text not null check (
    event_type in ('tracking_started','tp1','tp2','trailing_activated',
                   'initial_stop','trailing_stop','ambiguous_stop')
  ),
  candle_time timestamptz not null,
  payload jsonb not null default '{}'::jsonb,
  notified boolean not null default false,
  created_at timestamptz not null default now(),
  primary key(signal_key,event_type)
);
create index if not exists btc_signal_events_time_idx on public.btc_signal_events(candle_time desc);
alter table public.btc_signal_events enable row level security;
revoke all on public.btc_signal_events from anon, authenticated;
grant select, insert, update on public.btc_signal_events to service_role;
