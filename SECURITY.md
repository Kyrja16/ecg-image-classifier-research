# Security and privacy

## Reporting

Do not open a public issue containing credentials, patient data, ECG headers,
local file paths or screenshots with identifying information.

## Checkpoints

The published release checkpoint is restricted to tensors and primitive
metadata, loaded with PyTorch `weights_only=True`, and checked against a pinned
SHA-256. PyTorch legacy checkpoints may contain executable pickle data. The
loader refuses to deserialize such files unless the caller explicitly enables
the legacy trust override. Use that override only for a source and hash you
have independently verified.

## Local cleanup note

A Telegram bot token was found hard-coded in an old local project. That file is
not copied here. The token should be revoked through BotFather before any old
folder is shared or archived outside the machine.

The old archive also contains ECG photographs named with a person's surname and
date. Those files are outside this repository and must remain private unless a
documented de-identification and consent process permits release.

## Local exports

The desktop application does not upload files. A PDF export can contain the
selected ECG image, and a batch CSV contains source filenames. Treat both as
potentially identifying local data and de-identify them before sharing.
