# Your license

A Pro license is a key that SimSentry checks on your machine. This page
covers how keys renew, what happens when one expires, and the terms of the
trial, seats and refunds. The [license terms](https://simsentry.io/license.html)
are the binding text.

## Monthly licenses

Each paid invoice emails a fresh key. The email and its subject line give the
date the key is valid until, and the next invoice sends a new key before that
date. When a new key arrives, replace the stored one: the CI secret,
`SIMSENTRY_LICENSE` or `~/.simsentry/license.key`. The previous key keeps
working until its own expiry date.

## Annual licenses

An annual license never renews by itself. Renewing is a new purchase at the
price of the day, and it sends a new key. Replace the old key wherever you
stored it.

## When a license expires

These stop with a license notice:

- the `pro` and `pro-limits` suites
- any seed with moving people or vehicles
- the Isaac Sim engine
- the scenario generator
- the HTML and JSON evidence reports

A Gazebo run then records no rosbag, and its gates read the streams the run
records, as on the free package. The files you already produced stay on disk
and stay readable: reports, replay bundles and generated seed files. Running
a bundle or a seed again needs a valid key when it uses a feature in the
list above, such as moving people or vehicles. The free package is not
affected.

## The trial

The trial lasts 14 days and gives the full features of the tier you pick. A
card is required. The trial becomes a monthly license unless you cancel
before day 14, and a trial canceled before day 14 is never charged. The trial
key then expires by itself. Each company gets one trial.

## Canceling

Every trial and monthly key email links Stripe's customer portal. Sign in
there with your purchase email to cancel or to change your card. Canceling
stops future billing, and your latest key works until its expiry date. An
annual license has nothing to cancel.

## Seats

An Indie license covers one engineer. A Team license covers up to 10
engineers in one company. For more engineers or several companies, write to
support@simsentry.io.

## Refunds

Your first purchase of a paid tier carries a 14-day money-back guarantee.
Write to support@simsentry.io within 14 days of the purchase. The
[refund policy](https://simsentry.io/refund.html) has the details.

## Support

Write to support@simsentry.io. The first response comes within 2 business
days.
