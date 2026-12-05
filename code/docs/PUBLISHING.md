<!--
SPDX-FileCopyrightText: 2026 Abdallah Srayeldine and co-authors
SPDX-License-Identifier: Apache-2.0
-->
# Publishing and archiving

1. Confirm that every author and, if required, their institution agree to the licences, and that patent and publication timing is settled.
2. Publish **only this `code/` folder**, as the root of a repository whose history holds nothing else. The private repository that contains it also holds
   unpublished papers and a draft application, in its files and in its history, so it must not be made public as it is.
3. Test the public link while signed out.
4. **Zenodo (DOI).** Sign in at <https://zenodo.org> with GitHub, enable the public repository under *Account → GitHub*, then create a GitHub release (tag `v0.1.0`).
   Zenodo archives the release and issues a DOI. Add the DOI badge to `README.md`.
5. **Software Heritage.** Open <https://archive.softwareheritage.org/save/>, choose origin type `git`, paste the repository address and submit.
   Record the returned identifier (`swh:1:...`) in `README.md`.
