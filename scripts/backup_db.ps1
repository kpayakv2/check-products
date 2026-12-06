# =============================================================================
# backup_db.ps1 — Thai Product Taxonomy DB Backup / Restore (ใช้ย้ายเครื่องได้)
# =============================================================================
# Backup ข้อมูลทุกตารางใน schema public (schema มาจาก migrations ใน git)
# → เก็บไว้ใน D:\product_checker\backups\ เป็นคู่ไฟล์:
#     <timestamp>_data.sql       — pg_dump --data-only --disable-triggers
#     <timestamp>_manifest.json  — จำนวนแถวต่อตาราง + migration version ตอน backup
#
# Restore ทำใน transaction เดียว: TRUNCATE → โหลดข้อมูล → เทียบจำนวนแถวกับ manifest
# ถ้าไม่ตรงหรือ error ใดๆ → ROLLBACK ทั้งหมด ข้อมูลเดิมไม่เสีย
#
# วิธีใช้:
#   .\scripts\backup_db.ps1                              # Backup
#   .\scripts\backup_db.ps1 -List                        # ดู backup ที่มีอยู่
#   .\scripts\backup_db.ps1 -Restore -DryRun             # ทดลอง restore แล้ว ROLLBACK (ตรวจว่าไฟล์ใช้ได้)
#   .\scripts\backup_db.ps1 -Restore                     # Restore ลง DB ว่าง (เครื่องใหม่)
#   .\scripts\backup_db.ps1 -Restore -Force              # Restore ทับ DB ที่มีข้อมูลอยู่แล้ว
#   .\scripts\backup_db.ps1 -Restore -RestoreFile <path> # ระบุไฟล์ _data.sql หรือ zip จาก Drive เอง
#
# ทุกครั้งที่ backup จะ zip (_data.sql + _manifest.json + รหัสลับ) ไปวางใน $CLOUD_DIR
# ซึ่ง Google Drive ซิงก์ขึ้นคลาวด์ให้เอง
#
# ย้ายเครื่อง: ลง Google Drive for Desktop → git clone → npx supabase start (ใน taxonomy-app/)
#   → รัน -Restore -RestoreFile <zip ล่าสุดใน Drive>  (คืน .env.local / .cloudflared ให้ด้วยถ้ายังไม่มี)
#
# ไฟล์นี้ต้องเป็น UTF-8 มี BOM — Windows PowerShell 5.1 (มีในเครื่องใหม่ทุกเครื่อง)
# อ่านไฟล์ไม่มี BOM เป็น ANSI แล้วข้อความไทย parse ไม่ผ่าน
# =============================================================================

param(
    [switch]$Restore,
    [switch]$List,
    [switch]$DryRun,
    [switch]$Force,
    [string]$RestoreFile = ""
)

# ─── Config ──────────────────────────────────────────────────────────────────
$PROJECT_ID = "product_checker"
$CONTAINER  = "supabase_db_$PROJECT_ID"
# supabase_admin เป็น superuser — --disable-triggers ต้องใช้ (postgres ไม่ใช่ superuser)
# ปิด trigger ตอน restore เพื่อไม่ให้ audit_* เขียน audit_logs ซ้ำ และ updated_at ถูกทับ
$DB_USER    = "supabase_admin"
$DB_NAME    = "postgres"
$DB_HOST    = "127.0.0.1"
$DB_PORT    = 54325
$DB_PASS    = "postgres"
$script:USE_PYTHON_DB = $false

# โฟลเดอร์เก็บ backup (อยู่บน D:\ นอก Docker ทั้งหมด)
$BACKUP_DIR = "D:\product_checker\backups"
$KEEP_DAYS  = 7    # เก็บ backup ย้อนหลังกี่วัน (Clean PC Rule) — ไม่ลบชุดล่าสุดเสมอ

# โฟลเดอร์ที่ Google Drive for Desktop (โหมด mirror) ซิงก์ขึ้นคลาวด์ — วาง zip ไว้ที่นี่
# zip มีรหัสลับด้วย (ผู้ใช้ตัดสินใจเอาขึ้น 2026-10-21) ใครเข้าบัญชี Drive ได้ = ได้รหัสพวกนี้
$CLOUD_DIR  = "D:\ไดรฟ์ของฉัน\backup-check-products"
$CLOUD_KEEP = 5    # เก็บ zip บนคลาวด์กี่ชุดล่าสุด

# ไฟล์ที่ไม่อยู่ใน git และไม่อยู่ใน DB แต่ขาดไม่ได้ตอนย้ายเครื่อง
#   .env.local            — INTERNAL_API_SECRET (ไม่มี = ทุกปุ่มบันทึกได้ 401)
#   .cloudflared          — tunnel ของ check.smilesboo.com
#   feedback_model.joblib — โมเดล ML RandomForest สำหรับตรวจซ้ำ
$REPO_ROOT = Split-Path $PSScriptRoot -Parent
$SECRETS = [ordered]@{
    "env.local"             = Join-Path $REPO_ROOT "taxonomy-app\.env.local"
    "cloudflared"           = Join-Path $HOME ".cloudflared"
    "feedback_model.joblib" = Join-Path $REPO_ROOT "model_cache\feedback_model.joblib"
}
# ─────────────────────────────────────────────────────────────────────────────

# InvariantCulture — locale ไทยจะได้ปี พ.ศ. (2569…) ทำให้ชื่อไฟล์สับสน
$TIMESTAMP = (Get-Date).ToString("yyyyMMdd_HHmmss", [cultureinfo]::InvariantCulture)

# จำนวนแถวจริงทุกตารางใน public (ไม่ใช้ reltuples ที่เป็นค่าประมาณ)
$COUNT_SQL = @"
select table_name || '|' || (xpath('/row/c/text()', query_to_xml(format('select count(*) as c from public.%I', table_name), false, true, '')))[1]::text
from information_schema.tables
where table_schema = 'public' and table_type = 'BASE TABLE'
order by table_name;
"@
$MIGRATION_SQL = "select coalesce(max(version), '') from supabase_migrations.schema_migrations;"

# ─── Helper Functions ─────────────────────────────────────────────────────────
function Write-Header {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  Thai Product DB Backup — $TIMESTAMP" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ""
}

function Get-PythonExe {
    $venvPy = Join-Path $REPO_ROOT ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) { return $venvPy }
    return "python"
}

function Invoke-PythonDb([string]$code, [string[]]$scriptArgs = @()) {
    $py = Get-PythonExe
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) "backup_py_$([guid]::NewGuid().ToString('N')).py"
    [System.IO.File]::WriteAllText($tmp, $code, (New-Object System.Text.UTF8Encoding $false))
    try {
        $dsn = "postgresql://${DB_USER}:${DB_PASS}@${DB_HOST}:${DB_PORT}/${DB_NAME}"
        $out = & $py $tmp $dsn @scriptArgs 2>&1
        if ($LASTEXITCODE -ne 0) {
            Write-Host "❌ Python DB fallback ล้มเหลว: $($out -join "`n")" -ForegroundColor Red
            exit 1
        }
        return $out
    } finally {
        Remove-Item $tmp -Force -ErrorAction SilentlyContinue
    }
}

function Check-Supabase {
    Write-Host "🔍 ตรวจสอบ Supabase..." -ForegroundColor Yellow
    $result = docker ps --filter "name=$CONTAINER" --format "{{.Names}}" 2>$null
    if ($LASTEXITCODE -eq 0 -and $result) {
        $script:USE_PYTHON_DB = $false
        Write-Host "✅ Supabase พร้อม ($result)" -ForegroundColor Green
        return
    }

    $py = Get-PythonExe
    $probe = & $py -c "import psycopg2; c=psycopg2.connect('postgresql://${DB_USER}:${DB_PASS}@${DB_HOST}:${DB_PORT}/${DB_NAME}', connect_timeout=4); cur=c.cursor(); cur.execute('SELECT current_user, usesuper FROM pg_user WHERE usename = current_user'); print(cur.fetchone()); c.close()" 2>$null
    if ($LASTEXITCODE -eq 0 -and $probe) {
        $script:USE_PYTHON_DB = $true
        Write-Host "✅ Supabase พร้อมผ่าน TCP ${DB_HOST}:${DB_PORT} (โหมด fallback ไม่ใช้ Docker pipe)" -ForegroundColor Green
        return
    }

    Write-Host "❌ Supabase ไม่ได้รันอยู่!" -ForegroundColor Red
    Write-Host "   รัน: npx supabase start  (ใน taxonomy-app/) ก่อนแล้วลองใหม่" -ForegroundColor Gray
    exit 1
}

function Invoke-Psql([string]$sql) {
    if ($script:USE_PYTHON_DB) {
        $pyCode = @'
import sys, psycopg2
dsn, sql = sys.argv[1], sys.argv[2]
conn = psycopg2.connect(dsn, connect_timeout=10)
try:
    cur = conn.cursor()
    cur.execute(sql)
    for row in cur.fetchall():
        print("" if len(row) == 1 and row[0] is None else "|".join("" if v is None else str(v) for v in row))
    conn.commit()
finally:
    conn.close()
'@
        return Invoke-PythonDb $pyCode @($sql)
    }

    $out = docker exec $CONTAINER psql -U $DB_USER -d $DB_NAME -At -v ON_ERROR_STOP=1 -c $sql 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ psql ล้มเหลว: $out" -ForegroundColor Red
        exit 1
    }
    return $out
}

function Get-RowCounts {
    $counts = [ordered]@{}
    foreach ($line in (Invoke-Psql $COUNT_SQL)) {
        $name, $n = $line -split '\|'
        $counts[$name] = [int64]$n
    }
    return $counts
}

function Get-MigrationVersion {
    return [string](Invoke-Psql $MIGRATION_SQL)
}

function Do-Backup {
    Write-Header
    Check-Supabase

    if (-not (Test-Path $BACKUP_DIR)) {
        New-Item -ItemType Directory -Path $BACKUP_DIR -Force | Out-Null
        Write-Host "📁 สร้างโฟลเดอร์: $BACKUP_DIR" -ForegroundColor Gray
    }

    $dataFile     = "$BACKUP_DIR\${TIMESTAMP}_data.sql"
    $manifestFile = "$BACKUP_DIR\${TIMESTAMP}_manifest.json"

    Write-Host ""
    Write-Host "📦 กำลัง Backup ข้อมูล schema public..." -ForegroundColor Yellow

    # นับก่อน dump — ถ้ามีคนเขียนระหว่าง dump จำนวนอาจไม่ตรง restore จะ ROLLBACK ให้เห็นทันที
    $counts    = Get-RowCounts
    $migration = Get-MigrationVersion

    if ($script:USE_PYTHON_DB) {
        $dumpCode = @'
import sys, psycopg2
dsn, data_file = sys.argv[1], sys.argv[2]
conn = psycopg2.connect(dsn, connect_timeout=15)
conn.set_session(readonly=True)
try:
    cur = conn.cursor()
    cur.execute("""
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name
    """)
    tables = [r[0] for r in cur.fetchall()]
    with open(data_file, "w", encoding="utf-8", newline="\n") as f:
        f.write("--\n-- PostgreSQL database dump (TCP fallback)\n--\n\n")
        f.write("SET statement_timeout = 0;\nSET lock_timeout = 0;\nSET client_encoding = 'UTF8';\n")
        f.write("SET standard_conforming_strings = on;\nSELECT pg_catalog.set_config('search_path', '', false);\n")
        f.write("SET check_function_bodies = false;\nSET row_security = off;\n\n")
        for tbl in tables:
            cur.execute("""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = %s
                ORDER BY ordinal_position
            """, (tbl,))
            cols = [f'"{c[0]}"' for c in cur.fetchall()]
            col_list = ", ".join(cols)
            f.write(f'SET SESSION AUTHORIZATION DEFAULT;\nALTER TABLE public."{tbl}" DISABLE TRIGGER ALL;\n')
            f.write(f'COPY public."{tbl}" ({col_list}) FROM stdin;\n')
            cur.copy_expert(f'COPY public."{tbl}" ({col_list}) TO STDOUT', f)
            f.write("\\.\n")
            f.write(f'ALTER TABLE public."{tbl}" ENABLE TRIGGER ALL;\n\n')
finally:
    conn.close()
'@
        $null = Invoke-PythonDb $dumpCode @($dataFile)
    } else {
        # dump ใน container แล้ว docker cp ออกมา — ไม่ผ่าน pipe ของ PowerShell
        # ซึ่งอาจแปลง encoding จนภาษาไทยเพี้ยน
        docker exec $CONTAINER pg_dump -U $DB_USER -d $DB_NAME `
            --data-only --schema=public --disable-triggers --no-owner `
            -f /tmp/backup_data.sql 2>&1 | Where-Object { $_ -notmatch "circular foreign-key|detail: taxonomy_nodes|hint:" }
        if ($LASTEXITCODE -ne 0) {
            Write-Host "❌ pg_dump ล้มเหลว" -ForegroundColor Red
            exit 1
        }
        docker cp "${CONTAINER}:/tmp/backup_data.sql" $dataFile | Out-Null
        docker exec $CONTAINER rm -f /tmp/backup_data.sql
    }

    $modelArtifacts = [ordered]@{}
    $artifactPaths = [ordered]@{
        "feedback_model.joblib"                     = Join-Path $REPO_ROOT "model_cache\feedback_model.joblib"
        "minilm-thai-products-v1/model.safetensors" = Join-Path $REPO_ROOT "model_cache\minilm-thai-products-v1\model.safetensors"
    }
    foreach ($item in $artifactPaths.GetEnumerator()) {
        if (Test-Path $item.Value) {
            $fi = Get-Item $item.Value
            $sha = (Get-FileHash $item.Value -Algorithm SHA256).Hash
            $modelArtifacts[$item.Key] = [ordered]@{
                size_bytes = [int64]$fi.Length
                sha256     = $sha
            }
        }
    }

    [ordered]@{
        created_at        = (Get-Date).ToString("o")
        migration_version = $migration
        row_counts        = $counts
        model_artifacts   = $modelArtifacts
    } | ConvertTo-Json -Depth 4 | Set-Content -Path $manifestFile -Encoding utf8

    Write-Host ""
    $counts.GetEnumerator() | ForEach-Object {
        Write-Host ("  → {0,-32} {1,8:N0} แถว" -f $_.Key, $_.Value) -ForegroundColor Gray
    }
    $sizeMB = [math]::Round((Get-Item $dataFile).Length / 1MB, 1)
    Write-Host ""
    Write-Host "📊 สรุป: $($counts.Count) ตาราง, $sizeMB MB, migration $migration" -ForegroundColor Cyan
    Write-Host "📂 $dataFile" -ForegroundColor Gray
    Write-Host "📂 $manifestFile" -ForegroundColor Gray

    # ลบ backup เก่ากว่า KEEP_DAYS วัน (Clean PC Rule)
    $cutoff = (Get-Date).AddDays(-$KEEP_DAYS)
    $oldFiles = Get-ChildItem $BACKUP_DIR -File |
        Where-Object { $_.Name -match '_(data\.sql|manifest\.json)$' -and $_.LastWriteTime -lt $cutoff -and -not $_.Name.StartsWith($TIMESTAMP) }
    if ($oldFiles.Count -gt 0) {
        $oldFiles | Remove-Item -Force
        Write-Host "🗑️  ลบ backup เก่ากว่า $KEEP_DAYS วัน: $($oldFiles.Count) ไฟล์" -ForegroundColor Gray
    }

    Copy-ToCloud $dataFile $manifestFile

    Write-Host ""
    Write-Host "✅ Backup เสร็จสมบูรณ์! ทดสอบไฟล์ได้ด้วย: .\scripts\backup_db.ps1 -Restore -DryRun" -ForegroundColor Green
    Write-Host ""
}

function Copy-ToCloud([string]$dataFile, [string]$manifestFile) {
    Write-Host ""
    Write-Host "☁️  ส่งขึ้น Google Drive..." -ForegroundColor Yellow
    $cloudRoot = Split-Path $CLOUD_DIR -Parent
    if (-not (Test-Path $cloudRoot)) {
        Write-Host "⚠️  ไม่พบโฟลเดอร์ Google Drive ($cloudRoot) — ข้าม backup ขึ้นคลาวด์" -ForegroundColor Yellow
        return
    }
    if (-not (Test-Path $CLOUD_DIR)) { New-Item -ItemType Directory -Path $CLOUD_DIR -Force | Out-Null }

    # รวมไฟล์ไว้ในโฟลเดอร์ชั่วคราวก่อน zip ให้ได้โครงสร้าง: _data.sql, _manifest.json, secrets\...
    $staging = Join-Path ([System.IO.Path]::GetTempPath()) "backup_staging_$TIMESTAMP"
    New-Item -ItemType Directory -Path "$staging\secrets" -Force | Out-Null
    Copy-Item $dataFile, $manifestFile $staging
    foreach ($entry in $SECRETS.GetEnumerator()) {
        if (Test-Path $entry.Value) {
            Copy-Item $entry.Value "$staging\secrets\$($entry.Key)" -Recurse
        } else {
            Write-Host "  ⚠️  ไม่พบ $($entry.Value) — ไม่ได้ใส่ใน zip" -ForegroundColor Yellow
        }
    }

    $zipFile = Join-Path $CLOUD_DIR "${TIMESTAMP}_check-products.zip"
    Compress-Archive -Path "$staging\*" -DestinationPath $zipFile -CompressionLevel Optimal
    Remove-Item $staging -Recurse -Force

    $sizeMB = [math]::Round((Get-Item $zipFile).Length / 1MB, 1)
    Write-Host "  → $zipFile ($sizeMB MB)" -ForegroundColor Gray

    $old = @(Get-ChildItem $CLOUD_DIR -Filter "*_check-products.zip" | Sort-Object Name -Descending | Select-Object -Skip $CLOUD_KEEP)
    if ($old.Count -gt 0) {
        $old | Remove-Item -Force
        Write-Host "  🗑️  ลบ zip เก่าบนคลาวด์ (เก็บ $CLOUD_KEEP ชุดล่าสุด): $($old.Count) ไฟล์" -ForegroundColor Gray
    }

    # ซิงก์โฟลเดอร์โมเดลจัดหมวดเฉพาะเมื่อปลายทางยังไม่มีหรือขนาด/eval_report.json เปลี่ยน (ไม่ยัดซ้ำใน zip)
    $localModelDir = Join-Path $REPO_ROOT "model_cache\minilm-thai-products-v1"
    if (Test-Path $localModelDir) {
        $cloudModelDir = Join-Path $CLOUD_DIR "models\minilm-thai-products-v1"
        $needSync = $false
        if (-not (Test-Path $cloudModelDir)) {
            $needSync = $true
        } else {
            $localSafe = Join-Path $localModelDir "model.safetensors"
            $cloudSafe = Join-Path $cloudModelDir "model.safetensors"
            if ((Test-Path $localSafe) -and (-not (Test-Path $cloudSafe) -or (Get-Item $localSafe).Length -ne (Get-Item $cloudSafe).Length)) {
                $needSync = $true
            }
            $localEval = Join-Path $localModelDir "eval_report.json"
            $cloudEval = Join-Path $cloudModelDir "eval_report.json"
            if ((Test-Path $localEval) -and (-not (Test-Path $cloudEval) -or (Get-FileHash $localEval -Algorithm SHA256).Hash -ne (Get-FileHash $cloudEval -Algorithm SHA256).Hash)) {
                $needSync = $true
            }
        }

        if ($needSync) {
            $modelsRoot = Split-Path $cloudModelDir -Parent
            if (-not (Test-Path $modelsRoot)) { New-Item -ItemType Directory -Path $modelsRoot -Force | Out-Null }
            if (Test-Path $cloudModelDir) { Remove-Item $cloudModelDir -Recurse -Force }
            Copy-Item $localModelDir $cloudModelDir -Recurse -Force
            Write-Host "  🧠 ซิงก์โมเดล minilm-thai-products-v1 → $cloudModelDir" -ForegroundColor Green
        } else {
            Write-Host "  ⏭️  โมเดลบนคลาวด์ตรงกับเครื่องแล้ว ($cloudModelDir) — ข้ามการซิงก์" -ForegroundColor Gray
        }
    }
    Write-Host "✅ วางใน Google Drive แล้ว — โปรแกรม Drive จะอัปโหลดเอง (ดูสถานะที่ไอคอน Drive ใน taskbar)" -ForegroundColor Green
}

# ย้ายเครื่อง: แตก zip จาก Drive → คืนรหัสลับที่เครื่องนี้ยังไม่มี → คืน path ของ _data.sql
function Expand-CloudZip([string]$zipFile) {
    $dest = Join-Path $BACKUP_DIR ([System.IO.Path]::GetFileNameWithoutExtension($zipFile))
    if (-not (Test-Path $dest)) {
        New-Item -ItemType Directory -Path $dest -Force | Out-Null
        Expand-Archive -Path $zipFile -DestinationPath $dest
    }
    Write-Host "📦 แตก zip ไว้ที่: $dest" -ForegroundColor Gray

    foreach ($entry in $SECRETS.GetEnumerator()) {
        $src = Join-Path $dest "secrets\$($entry.Key)"
        if (-not (Test-Path $src)) { continue }
        if (Test-Path $entry.Value) {
            # ไม่ทับของที่มีอยู่ — เครื่องนี้อาจตั้งค่าไว้แล้ว
            Write-Host "  ⏭️  มี $($entry.Value) อยู่แล้ว — ไม่ทับ (ของใน zip อยู่ที่ $src)" -ForegroundColor Gray
        } elseif ($DryRun) {
            Write-Host "  🧪 จะคืน $($entry.Value) (DryRun — ไม่ได้ copy)" -ForegroundColor Gray
        } else {
            $parent = Split-Path $entry.Value -Parent
            if ($parent -and -not (Test-Path $parent)) {
                New-Item -ItemType Directory -Path $parent -Force | Out-Null
            }
            Copy-Item $src $entry.Value -Recurse
            Write-Host "  🔑 คืน $($entry.Value)" -ForegroundColor Green
        }
    }

    $localModelDir = Join-Path $REPO_ROOT "model_cache\minilm-thai-products-v1"
    $localSafetensors = Join-Path $localModelDir "model.safetensors"
    if (Test-Path $localSafetensors) {
        Write-Host "  ⏭️  มี $localSafetensors อยู่แล้ว — ไม่ทับ" -ForegroundColor Gray
    } else {
        $cloudModelDir = Join-Path $CLOUD_DIR "models\minilm-thai-products-v1"
        $colabModelDir = Join-Path (Split-Path $CLOUD_DIR -Parent) "colab-check-products\models\minilm-thai-products-v1"
        $modelSrc = @($cloudModelDir, $colabModelDir) | Where-Object { Test-Path (Join-Path $_ "model.safetensors") } | Select-Object -First 1
        if ($modelSrc) {
            if ($DryRun) {
                Write-Host "  🧪 จะคืน $localModelDir จาก $modelSrc (DryRun — ไม่ได้ copy)" -ForegroundColor Gray
            } else {
                $modelParent = Split-Path $localModelDir -Parent
                if ($modelParent -and -not (Test-Path $modelParent)) {
                    New-Item -ItemType Directory -Path $modelParent -Force | Out-Null
                }
                Copy-Item $modelSrc $localModelDir -Recurse -Force
                Write-Host "  🧠 คืน $localModelDir จาก $modelSrc" -ForegroundColor Green
            }
        } else {
            Write-Host "  ⚠️  ไม่พบ model_cache\minilm-thai-products-v1 ใน $cloudModelDir หรือ $colabModelDir" -ForegroundColor Yellow
        }
    }
    Write-Host "  ⚠️  .cloudflared\config.yml อ้าง path เต็ม C:\Users\<ชื่อ>\... — ถ้าชื่อผู้ใช้ Windows เปลี่ยน ต้องแก้ credentials-file" -ForegroundColor Yellow
    Write-Host ""

    return Get-ChildItem $dest -Filter "*_data.sql" | Select-Object -First 1 -ExpandProperty FullName
}

function Do-List {
    Write-Host ""
    Write-Host "📂 Backup Files ใน $BACKUP_DIR" -ForegroundColor Cyan
    Write-Host "─────────────────────────────────────────────" -ForegroundColor Gray

    $files = @()
    if (Test-Path $BACKUP_DIR) {
        $files = @(Get-ChildItem $BACKUP_DIR -Filter "*_data.sql" | Sort-Object Name -Descending)
    }
    if ($files.Count -eq 0) {
        Write-Host "⚠️  ยังไม่มี backup เลย" -ForegroundColor Yellow
        return
    }

    $files | ForEach-Object {
        $sizeMB = [math]::Round($_.Length / 1MB, 1)
        $manifest = $_.FullName -replace '_data\.sql$', '_manifest.json'
        $note = if (Test-Path $manifest) {
            $m = Get-Content $manifest -Raw -Encoding utf8 | ConvertFrom-Json
            "products: $($m.row_counts.products), migration $($m.migration_version)"
        } else { "⚠️ ไม่มี manifest" }
        Write-Host "  📄 $($_.Name)  ($sizeMB MB)  [$note]" -ForegroundColor White
    }

    Write-Host ""
    Write-Host "รวม: $($files.Count) ชุด" -ForegroundColor Gray
    Write-Host ""
}

function Do-Restore {
    Write-Header
    Check-Supabase

    if ($RestoreFile) {
        $dataFile = (Resolve-Path $RestoreFile -ErrorAction SilentlyContinue).Path
        if ($dataFile -and $dataFile.EndsWith(".zip")) { $dataFile = Expand-CloudZip $dataFile }
    } else {
        $dataFile = Get-ChildItem $BACKUP_DIR -Filter "*_data.sql" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $dataFile -or -not (Test-Path $dataFile)) {
        Write-Host "❌ ไม่พบไฟล์ backup ($(if ($RestoreFile) { $RestoreFile } else { $BACKUP_DIR }))" -ForegroundColor Red
        exit 1
    }
    $manifestFile = $dataFile -replace '_data\.sql$', '_manifest.json'
    if (-not (Test-Path $manifestFile)) {
        Write-Host "❌ ไม่พบ manifest คู่กัน: $manifestFile" -ForegroundColor Red
        Write-Host "   ต้อง copy ทั้ง _data.sql และ _manifest.json มาด้วยกัน" -ForegroundColor Gray
        exit 1
    }
    $manifest = Get-Content $manifestFile -Raw -Encoding utf8 | ConvertFrom-Json

    Write-Host "📅 Restore จาก: $dataFile" -ForegroundColor Yellow
    if ($DryRun) { Write-Host "🧪 DryRun — จะ ROLLBACK ทุกอย่างหลังตรวจเสร็จ" -ForegroundColor Yellow }
    Write-Host ""

    # schema ต้องตรงกับตอน backup — ไม่งั้นคอลัมน์อาจไม่ตรงกับ COPY ใน dump
    $migration = Get-MigrationVersion
    if ($migration -ne $manifest.migration_version) {
        Write-Host "❌ migration ไม่ตรง: DB นี้ $migration แต่ backup $($manifest.migration_version)" -ForegroundColor Red
        Write-Host "   git pull ให้ตรงกับเครื่องที่ backup แล้วรัน npx supabase migration up --local" -ForegroundColor Gray
        exit 1
    }

    $expected = $manifest.row_counts.PSObject.Properties
    $current  = Get-RowCounts
    $missing  = @($expected.Name | Where-Object { -not $current.Contains($_) })
    if ($missing.Count -gt 0) {
        Write-Host "❌ ไม่มีตารางใน DB นี้: $($missing -join ', ')" -ForegroundColor Red
        exit 1
    }

    $nonEmpty = @($current.GetEnumerator() | Where-Object { $_.Value -gt 0 })
    if ($nonEmpty.Count -gt 0 -and -not $Force -and -not $DryRun) {
        Write-Host "❌ DB นี้มีข้อมูลอยู่แล้ว — restore จะลบข้อมูลทุกตารางใน public ทิ้ง:" -ForegroundColor Red
        $nonEmpty | ForEach-Object { Write-Host ("     {0,-32} {1,8:N0} แถว" -f $_.Key, $_.Value) -ForegroundColor Gray }
        Write-Host "   แน่ใจแล้วให้รันซ้ำพร้อม -Force (หรือ backup ก่อน)" -ForegroundColor Gray
        exit 1
    }

    Write-Host "  → กำลังโหลดข้อมูล..." -ForegroundColor Gray
    if ($script:USE_PYTHON_DB) {
        $py = Get-PythonExe
        $tmpRestore = Join-Path ([System.IO.Path]::GetTempPath()) "restore_py_$TIMESTAMP.py"
        $restoreCode = @'
import io, json, re, sys, psycopg2
dsn, data_file, manifest_file, dry_run_flag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
manifest = json.loads(open(manifest_file, "r", encoding="utf-8-sig").read())
expected = {k: int(v) for k, v in manifest["row_counts"].items()}

conn = psycopg2.connect(dsn, connect_timeout=15)
conn.autocommit = False
try:
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public' AND table_type='BASE TABLE' ORDER BY table_name")
    tables = [r[0] for r in cur.fetchall()]
    for t in tables:
        cur.execute(f'ALTER TABLE public."{t}" DISABLE TRIGGER ALL')
    tbl_list = ", ".join(f'public."{t}"' for t in tables)
    cur.execute(f"TRUNCATE {tbl_list} RESTART IDENTITY CASCADE")
    cur.execute("SET standard_conforming_strings = on")
    cur.execute("SET row_security = off")

    copy_header = None
    copy_buf = []
    with open(data_file, "r", encoding="utf-8", errors="strict") as f:
        for line in f:
            if copy_header is not None:
                if line.rstrip("\r\n") == "\\.":
                    payload = io.StringIO("".join(copy_buf))
                    cur.copy_expert(copy_header, payload)
                    copy_header = None
                    copy_buf = []
                else:
                    copy_buf.append(line)
            else:
                stripped = line.strip()
                if stripped.startswith("COPY ") and stripped.endswith("FROM stdin;"):
                    copy_header = stripped[:-1].replace("FROM stdin", "FROM STDIN")
                    copy_buf = []

    for t in tables:
        cur.execute(f'ALTER TABLE public."{t}" ENABLE TRIGGER ALL')

    mismatches = []
    for name in sorted(expected.keys()):
        cur.execute(f'SELECT count(*) FROM public."{name}"')
        actual = int(cur.fetchone()[0])
        want = expected[name]
        print(f"ROW|{name}|{want}|{actual}")
        if actual != want:
            mismatches.append(f"{name} ({want} vs {actual})")

    if mismatches:
        conn.rollback()
        print("ERROR: row count mismatch: " + ", ".join(mismatches))
        sys.exit(1)

    if dry_run_flag:
        conn.rollback()
    else:
        conn.commit()
except Exception as exc:
    conn.rollback()
    print(f"ERROR: {exc}")
    sys.exit(1)
finally:
    conn.close()
'@
        [System.IO.File]::WriteAllText($tmpRestore, $restoreCode, (New-Object System.Text.UTF8Encoding $false))
        $dsn = "postgresql://${DB_USER}:${DB_PASS}@${DB_HOST}:${DB_PORT}/${DB_NAME}"
        $out = & $py $tmpRestore $dsn $dataFile $manifestFile $(if ($DryRun) { "1" } else { "0" }) 2>&1
        $exit = $LASTEXITCODE
        Remove-Item $tmpRestore -Force -ErrorAction SilentlyContinue
    } else {
        # ทั้งหมดใน transaction เดียว: ถ้าโหลดพังหรือจำนวนแถวไม่ตรง → ROLLBACK อัตโนมัติ
        $tableList = ($current.Keys | ForEach-Object { "public.`"$_`"" }) -join ", "
        $expectedRows = ($expected | ForEach-Object { "('$($_.Name)', $($_.Value))" }) -join ",`n  "
        $checkRows = ($expected | ForEach-Object { "select '$($_.Name)', count(*) from public.`"$($_.Name)`"" }) -join "`n  union all "
        $finish = if ($DryRun) { "ROLLBACK;" } else { "COMMIT;" }

        $wrapper = @"
\set ON_ERROR_STOP on
BEGIN;
TRUNCATE $tableList RESTART IDENTITY CASCADE;
\i /tmp/restore_data.sql
SET search_path = public, pg_catalog;
CREATE TEMP TABLE _expected(name text, n bigint) ON COMMIT DROP;
INSERT INTO _expected VALUES
  $expectedRows;
CREATE TEMP TABLE _actual(name text, n bigint) ON COMMIT DROP;
INSERT INTO _actual
  $checkRows;
SELECT 'ROW|' || e.name || '|' || e.n || '|' || a.n FROM _expected e JOIN _actual a USING (name) ORDER BY e.name;
DO `$`$
DECLARE bad text;
BEGIN
  SELECT string_agg(e.name || ' (' || e.n || ' vs ' || a.n || ')', ', ') INTO bad
  FROM _expected e JOIN _actual a USING (name) WHERE e.n <> a.n;
  IF bad IS NOT NULL THEN
    RAISE EXCEPTION 'row count mismatch: %', bad;
  END IF;
END
`$`$;
$finish
"@
        $wrapperFile = Join-Path ([System.IO.Path]::GetTempPath()) "restore_wrapper_$TIMESTAMP.sql"
        # psql อ่าน BOM เป็นข้อความ — เขียนแบบไม่มี BOM (Windows PowerShell 5.1 ไม่มี -Encoding utf8NoBOM)
        [System.IO.File]::WriteAllText($wrapperFile, $wrapper, (New-Object System.Text.UTF8Encoding $false))

        docker cp $dataFile "${CONTAINER}:/tmp/restore_data.sql" | Out-Null
        docker cp $wrapperFile "${CONTAINER}:/tmp/restore_wrapper.sql" | Out-Null
        Remove-Item $wrapperFile -Force

        $out = docker exec $CONTAINER psql -U $DB_USER -d $DB_NAME -At -q -f /tmp/restore_wrapper.sql 2>&1
        $exit = $LASTEXITCODE
        docker exec $CONTAINER rm -f /tmp/restore_data.sql /tmp/restore_wrapper.sql
    }

    $rows = @($out | Where-Object { "$_" -like 'ROW|*' })
    foreach ($r in $rows) {
        $null, $name, $want, $got = "$r" -split '\|'
        $color = if ($want -eq $got) { "Gray" } else { "Red" }
        Write-Host ("  → {0,-32} {1,8:N0} / {2,8:N0} แถว" -f $name, [int64]$got, [int64]$want) -ForegroundColor $color
    }

    if ($exit -ne 0) {
        Write-Host ""
        Write-Host "❌ Restore ล้มเหลว — ROLLBACK แล้ว ข้อมูลเดิมไม่ถูกแตะ" -ForegroundColor Red
        $out | Where-Object { "$_" -match 'ERROR|FATAL' } | ForEach-Object { Write-Host "   $_" -ForegroundColor Red }
        exit 1
    }

    Write-Host ""
    if ($DryRun) {
        Write-Host "✅ DryRun ผ่าน: โหลดได้ครบ $($rows.Count) ตาราง จำนวนแถวตรง manifest — ROLLBACK แล้ว" -ForegroundColor Green
    } else {
        Write-Host "✅ Restore เสร็จสมบูรณ์! $($rows.Count) ตาราง จำนวนแถวตรง manifest" -ForegroundColor Green
        Write-Host "   FastAPI cache keyword_rules ไว้ตอนเริ่ม — restart FastAPI ก่อนใช้งาน" -ForegroundColor Gray
    }
    Write-Host ""
}

# ─── Main ────────────────────────────────────────────────────────────────────
if ($List)         { Do-List }
elseif ($Restore)  { Do-Restore }
else               { Do-Backup }
