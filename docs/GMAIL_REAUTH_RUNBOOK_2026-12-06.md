# Runbook de Re-autorización OAuth de Gmail y Escaneo Oct–Dic 2026

**Fecha de auditoría:** `2026-12-06`  
**Problema verificado:** al probar acceso read-only contra la API de Gmail con `~/.gmail-mcp/credentials.json` y los tres archivos de cliente OAuth locales, Google devuelve **`400 invalid_grant (Bad Request)`**.

---

## 1. Causa raíz exacta

1. `~/.gmail-mcp/credentials.json` tiene `expiry_date: 1790670298600` (`2026-09-29`).
2. La app OAuth asociada en Google Cloud Console está en modo **Testing**, donde los **refresh tokens expiran automáticamente a los 7 días** o quedan revocados tras inactividad/límite de consentimiento.
3. Por reglas de seguridad, el agente nunca intenta bypassear OAuth ni modificar credenciales sin consentimiento interactivo en navegador.

---

## 2. Cómo re-autorizar en 2 minutos (acción humana en navegador)

1. **Verificar cliente activo en `~/.gmail-mcp/`:** asegúrate de tener `gcp-oauth.keys.json` (no commitear jamás al repositorio).
2. *(Recomendado para que no caduque cada 7 días)* En [Google Cloud Console -> APIs & Services -> OAuth consent screen](https://console.cloud.google.com/apis/credentials/consent), cambia el estado de publicación de **Testing** a **In production** (para uso personal con tu cuenta Google; evita la revocación semanal del `refresh_token`, manteniendo scopes de solo lectura `https://www.googleapis.com/auth/gmail.readonly`).
3. **Ejecutar el flujo OAuth interactivo local (Windows PowerShell):**

```powershell
# Refresca el token abriendo tu navegador (autenticar la cuenta autorizada):
npx -y @gongrzhe/server-gmail-autoauth-mcp auth
```

4. Confirma que `~/.gmail-mcp/credentials.json` se ha actualizado con fecha de hoy (`Get-Item ~\.gmail-mcp\credentials.json`).

---

## 3. Escaneo read-only sugerido tras re-autorizar (`after:2026/09/29`)

Una vez renovado `~/.gmail-mcp/credentials.json`, lanza consultas read-only en Gmail MCP o script local filtrado por fecha para detectar novedades desde el último corte (`2026-09-29`):

- **Transparencia / España (CyL, Aragón, Murcia, Galicia, Andalucía, GEACAM, MITECO):**
  - `after:2026/09/29 (AIP/4082 OR Benuza OR "transparencia" OR CECOFOR OR "Maribel Ureta" OR GEACAM OR INFOCAM OR MITECO)`
- **Internacional / Europa / LATAM / AU (CONAF, ANEPC, ICNF, Firelogue, EFFIS, CEMS):**
  - `after:2026/09/29 (CONAF OR AR003T0011849 OR ANEPC OR ICNF OR "PT-FireSprd" OR Firelogue OR Fraunhofer OR EFFIS OR Copernicus)`
- **Concursos, ayudas, eventos y becas (Soria, Mihura, Relator, Horizon, ESA, CDTI, NEOTEC, Enisa):**
  - `after:2026/09/29 (Soria OR "IA Responsable" OR Mihura OR Relator OR "All Things Agentic" OR Horizon OR CDTI OR NEOTEC OR ENISA OR ESA OR NVIDIA)`

> [!IMPORTANT]
> Cualquier exportación o informe derivado de correos personales/burocráticos debe permanecer fuera de Git en rutas ignoradas por `.gitignore` (`docs/GMAIL_AUDIT_*`, `docs/GMAIL_REPLIES*`) y nunca exponer DNI, NIF, teléfonos ni copias `.eml`/`.pdf` en el árbol versionado.
