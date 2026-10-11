-- 20261011000000 created the 'uploads' bucket (approved as F-024) but also let the `public` role (anon included)
-- INSERT into it, which nothing approved and nothing in the app uses — the UI only downloads. Writes to storage
-- belong behind middleware.ts with the service role, like every other write (AGENTS.md § Authentication).
--
-- The public SELECT policy stays for now: ImportHistory.tsx and StorageImport.tsx download through the anon
-- client. Its exposure through the tunnel is part of F-001, which the owner deferred.
DROP POLICY IF EXISTS "Allow upload to uploads bucket" ON storage.objects;
