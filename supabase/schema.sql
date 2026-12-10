-- DocChat schema for Supabase (Postgres + pgvector).
-- Run once in the Supabase dashboard: SQL Editor -> New query -> paste -> Run.
-- Safe to re-run.

create extension if not exists vector;

-- One row per indexed file. (collection, file_hash) identifies a document, so the same file is
-- never embedded twice, and the app and the eval suite can share a project without colliding.
create table if not exists public.docchat_documents (
    collection   text        not null default 'documents',
    file_hash    text        not null,               -- SHA-256 of the raw file bytes
    file_name    text        not null,
    num_chunks   integer     not null default 0,
    summary      text,                               -- cached summary from the "لخّص" button
    created_at   timestamptz not null default now(),
    primary key (collection, file_hash)
);

create table if not exists public.docchat_chunks (
    id           text        primary key,            -- "<collection>:<hash prefix>-<chunk index>"
    collection   text        not null,
    file_hash    text        not null,
    file_name    text        not null,
    page_number  integer     not null,
    chunk_index  integer     not null,
    content      text        not null,
    embedding    vector(768) not null,               -- intfloat/multilingual-e5-base
    foreign key (collection, file_hash)
        references public.docchat_documents (collection, file_hash) on delete cascade
);

create index if not exists docchat_chunks_doc_idx
    on public.docchat_chunks (collection, file_hash, chunk_index);

-- HNSW index for fast approximate cosine search.
create index if not exists docchat_chunks_embedding_idx
    on public.docchat_chunks using hnsw (embedding vector_cosine_ops);

-- Vector search exposed as an RPC, since PostgREST cannot order by a vector distance itself.
create or replace function public.docchat_match_chunks(
    query_embedding vector(768),
    match_count     integer,
    p_collection    text,
    filter_hashes   text[] default null
)
returns table (
    id text,
    file_hash text,
    file_name text,
    page_number integer,
    chunk_index integer,
    content text,
    similarity double precision
)
language sql stable
as $$
    select c.id, c.file_hash, c.file_name, c.page_number, c.chunk_index, c.content,
           1 - (c.embedding <=> query_embedding) as similarity
    from public.docchat_chunks c
    where c.collection = p_collection
      and (filter_hashes is null or c.file_hash = any (filter_hashes))
    order by c.embedding <=> query_embedding
    limit match_count;
$$;

-- Row Level Security on, with no policies: the public anon key can read nothing.
-- The app talks to Supabase server-side with the service-role key, which bypasses RLS.
alter table public.docchat_documents       enable row level security;
alter table public.docchat_chunks enable row level security;
