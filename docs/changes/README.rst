Changelog fragments
===================

For each pull request that changes what users see, add one file in
``docs/changes/``. Never edit ``docs/source/changelog.rst`` directly.

Name the file ``<PR_or_issue>.<type>.rst``. Use the pull request number if
you have one, or the issue number before opening the pull request. Choose
``feature``, ``bugfix``, ``doc``, or ``misc``. For two entries of the same type,
use ``<number>.<type>.1.rst`` and ``<number>.<type>.2.rst``.

Write one short reStructuredText paragraph. Towncrier adds the bullet and
the final ``(#n)`` reference. For example, ``docs/changes/1296.bugfix.rst``
could contain::

   ``pop_rejchan`` now computes a separate spectrum for each continuous
   portion between boundary events.

The manual shows pending entries under **Unreleased**. Towncrier collects
them into the changelog at release time.
